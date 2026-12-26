#include "stratum/scripting/script_host.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/os.hpp"

#include <atomic>
#include <cstring>
#include <fstream>
#include <limits>
#include <system_error>

namespace stratum::scripting {

namespace {

std::atomic<uint64_t> g_temp_so_seq{1};

constexpr size_t kMaxModuleFileBytes = 128u * 1024u * 1024u;
constexpr size_t kMaxSerializedStateBytes = 16u * 1024u * 1024u;

std::filesystem::path make_unique_temp_so_path() {
    const uint64_t seq = g_temp_so_seq.fetch_add(1, std::memory_order_relaxed);
    const uint64_t pid = core::os_pid();
    const std::filesystem::path dir = core::os_temp_dir();
    return dir / ("stratum_script_" + std::to_string(pid) + "_" + std::to_string(seq) +
                  std::string(core::os_shared_library_extension()));
}

Result<uint64_t> hash_file_fnv1a(const std::filesystem::path& path) {
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Failed to stat script module: " + path.string()));
    }
    if (fsize == 0 || fsize > kMaxModuleFileBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Script module size out of valid bounds: " + path.string()));
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            "Failed to open script module: " + path.string()));
    }

    uint64_t h = kFnv1a64OffsetBasis;
    char buf[8192];
    while (ifs) {
        ifs.read(buf, sizeof(buf));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            h = hash_bytes(buf, static_cast<size_t>(got), h);
        }
    }
    if (ifs.bad()) {
        return std::unexpected(make_error(ErrorCode::IoError,
            "I/O error reading script module: " + path.string()));
    }
    return h;
}

Status validate_descriptor(const StratumScriptModuleDesc* desc,
                           const std::filesystem::path& path) {
    if (!desc) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "stratum_script_get_descriptor returned null for: " + path.string()));
    }
    if (desc->abi_version != STRATUM_SCRIPT_ABI_VERSION) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Script module ABI version mismatch in: " + path.string()));
    }
    if (!desc->create_instance || !desc->destroy_instance || !desc->on_update) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Script module missing required descriptor callbacks: " + path.string()));
    }
    return {};
}

struct OpenedLibrary {
    void* dl_handle = nullptr;
    const StratumScriptModuleDesc* desc = nullptr;
};

Result<OpenedLibrary> open_temp_library(const std::filesystem::path& temp_path,
                                        const std::filesystem::path& logical_path) {
    auto handle_res = core::os_load_library(temp_path);
    if (!handle_res) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Failed loading script module " + logical_path.string() + ": " + handle_res.error().message));
    }
    void* handle = *handle_res;

    auto sym_res = core::os_get_symbol(handle, "stratum_script_get_descriptor");
    if (!sym_res) {
        core::os_unload_library(handle);
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Missing stratum_script_get_descriptor in " + logical_path.string() + ": " + sym_res.error().message));
    }

    void* sym = *sym_res;
    StratumScriptGetDescriptorFn get_desc = nullptr;
    std::memcpy(&get_desc, &sym, sizeof(get_desc));
    const StratumScriptModuleDesc* desc = get_desc ? get_desc() : nullptr;

    if (auto valid = validate_descriptor(desc, logical_path); !valid) {
        core::os_unload_library(handle);
        return std::unexpected(valid.error());
    }

    return OpenedLibrary{handle, desc};
}

} // namespace

// --- TempSoGuard ---

TempSoGuard::TempSoGuard(std::filesystem::path path) : path_(std::move(path)) {}

TempSoGuard::~TempSoGuard() {
    reset();
}

TempSoGuard::TempSoGuard(TempSoGuard&& other) noexcept : path_(std::move(other.path_)) {
    other.path_.clear();
}

TempSoGuard& TempSoGuard::operator=(TempSoGuard&& other) noexcept {
    if (this != &other) {
        reset();
        path_ = std::move(other.path_);
        other.path_.clear();
    }
    return *this;
}

void TempSoGuard::reset(std::filesystem::path new_path) noexcept {
    if (!path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        path_.clear();
    }
    path_ = std::move(new_path);
}

std::filesystem::path TempSoGuard::release() noexcept {
    std::filesystem::path out = std::move(path_);
    path_.clear();
    return out;
}

// --- ScriptModuleHost ---

ScriptModuleHost::~ScriptModuleHost() {
    unload();
}

Status ScriptModuleHost::load(const std::filesystem::path& so_path,
                              const StratumScriptHostApi* host_api,
                              void* host_ctx) {
    if (!host_api || host_api->abi_version != STRATUM_SCRIPT_ABI_VERSION) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Invalid StratumScriptHostApi passed to ScriptModuleHost::load"));
    }

    std::error_code ec;
    if (!std::filesystem::exists(so_path, ec) || !std::filesystem::is_regular_file(so_path, ec)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Script module not found: " + so_path.string()));
    }

    auto hash_res = hash_file_fnv1a(so_path);
    if (!hash_res) {
        return std::unexpected(hash_res.error());
    }

    const auto mtime = std::filesystem::last_write_time(so_path, ec);

    TempSoGuard new_temp(make_unique_temp_so_path());
    if (!std::filesystem::copy_file(so_path, new_temp.path(),
                                    std::filesystem::copy_options::overwrite_existing, ec)) {
        return std::unexpected(make_error(ErrorCode::IoError,
            "Failed to copy script module to temp path: " + new_temp.path().string()));
    }

    auto lib_res = open_temp_library(new_temp.path(), so_path);
    if (!lib_res) {
        return std::unexpected(lib_res.error());
    }

    unload();

    module_path_ = so_path;
    last_mtime_ = mtime;
    content_hash_ = *hash_res;
    reload_count_ = 0;
    dl_handle_ = lib_res->dl_handle;
    desc_ = lib_res->desc;
    temp_so_ = std::move(new_temp);
    host_api_ = host_api;
    host_ctx_ = host_ctx;

    return {};
}

Status ScriptModuleHost::load_static(const StratumScriptModuleDesc* desc,
                                     const StratumScriptHostApi* host_api,
                                     void* host_ctx) {
    if (!host_api || host_api->abi_version != STRATUM_SCRIPT_ABI_VERSION) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Invalid StratumScriptHostApi passed to ScriptModuleHost::load_static"));
    }
    if (auto valid = validate_descriptor(desc, "<static>"); !valid) {
        return valid;
    }

    unload();

    module_path_.clear();
    last_mtime_ = {};
    content_hash_ = 0;
    reload_count_ = 0;
    dl_handle_ = nullptr;
    desc_ = desc;
    temp_so_.reset();
    host_api_ = host_api;
    host_ctx_ = host_ctx;

    return {};
}

void ScriptModuleHost::unload() noexcept {
    // Always destroy every live instance BEFORE calling dlclose().
    if (desc_ && desc_->destroy_instance) {
        for (InstanceSlot& slot : instances_) {
            if (slot.alive && slot.ptr) {
                desc_->destroy_instance(slot.ptr);
                slot.ptr = nullptr;
            }
            slot.alive = false;
        }
    }
    instances_.clear();
    free_indices_.clear();

    desc_ = nullptr;
    if (dl_handle_) {
        core::os_unload_library(dl_handle_);
        dl_handle_ = nullptr;
    }
    temp_so_.reset();
    module_path_.clear();
    last_mtime_ = {};
    content_hash_ = 0;
    host_api_ = nullptr;
    host_ctx_ = nullptr;
}

Status ScriptModuleHost::reload() {
    if (module_path_.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot reload module without a filesystem path"));
    }
    return reload_internal(module_path_);
}

Status ScriptModuleHost::reload_from(const std::filesystem::path& new_so_path) {
    return reload_internal(new_so_path);
}

Status ScriptModuleHost::reload_internal(const std::filesystem::path& target_path) {
    if (!is_loaded()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot reload an unloaded ScriptModuleHost"));
    }
    if (!is_dynamic()) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
            "Cannot hot-reload a statically registered module descriptor"));
    }

    std::error_code ec;
    if (!std::filesystem::exists(target_path, ec) ||
        !std::filesystem::is_regular_file(target_path, ec)) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Reload target module not found: " + target_path.string()));
    }

    auto hash_res = hash_file_fnv1a(target_path);
    if (!hash_res) {
        return std::unexpected(hash_res.error());
    }
    const auto new_mtime = std::filesystem::last_write_time(target_path, ec);

    TempSoGuard new_temp(make_unique_temp_so_path());
    if (!std::filesystem::copy_file(target_path, new_temp.path(),
                                    std::filesystem::copy_options::overwrite_existing, ec)) {
        return std::unexpected(make_error(ErrorCode::IoError,
            "Failed to copy updated script module to temp path: " + new_temp.path().string()));
    }

    // 1. Serialize all live instances under MemoryTag::Scripting BEFORE destroying them.
    struct SavedState {
        uint32_t slot_idx = 0;
        uint64_t entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
        ScriptingVector<uint8_t> bytes;
    };

    ScriptingVector<SavedState> saved_states;
    ScriptingVector<uint8_t> scratch(4096u);

    for (uint32_t i = 0; i < static_cast<uint32_t>(instances_.size()); ++i) {
        const InstanceSlot& slot = instances_[i];
        if (!slot.alive || !slot.ptr) {
            continue;
        }
        SavedState st;
        st.slot_idx = i;
        st.entity_packed = slot.entity_packed;

        if (desc_->serialize_state) {
            size_t needed = desc_->serialize_state(slot.ptr, scratch.data(), scratch.size());
            if (needed > kMaxSerializedStateBytes) {
                return std::unexpected(make_error(ErrorCode::ValidationError,
                    "Serialized script state exceeds maximum allowed size"));
            }
            if (needed > scratch.size()) {
                scratch.resize(needed);
                needed = desc_->serialize_state(slot.ptr, scratch.data(), scratch.size());
            }
            if (needed > scratch.size()) {
                return std::unexpected(make_error(ErrorCode::ScriptError,
                    "serialize_state reported inconsistent required size"));
            }
            if (needed > 0) {
                st.bytes.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(needed));
            }
        }
        saved_states.push_back(std::move(st));
    }
    scratch.clear();
    scratch.shrink_to_fit();

    // 2. Destroy every live instance BEFORE calling dlclose().
    for (InstanceSlot& slot : instances_) {
        if (slot.alive && slot.ptr) {
            desc_->destroy_instance(slot.ptr);
            slot.ptr = nullptr;
        }
    }

    // 3. Unload old library and remove old temp .so.
    desc_ = nullptr;
    if (dl_handle_) {
        core::os_unload_library(dl_handle_);
        dl_handle_ = nullptr;
    }
    temp_so_.reset();

    // 4. Open new .so from unique temp path.
    auto lib_res = open_temp_library(new_temp.path(), target_path);
    if (!lib_res) {
        // new_temp unlinks automatically on return. Mark slots dead so teardown stays clean.
        for (uint32_t i = 0; i < static_cast<uint32_t>(instances_.size()); ++i) {
            if (instances_[i].alive) {
                instances_[i].alive = false;
                instances_[i].ptr = nullptr;
                ++instances_[i].generation;
                free_indices_.push_back(i);
            }
        }
        return std::unexpected(lib_res.error());
    }

    dl_handle_ = lib_res->dl_handle;
    desc_ = lib_res->desc;
    temp_so_ = std::move(new_temp);
    module_path_ = target_path;
    last_mtime_ = new_mtime;
    content_hash_ = *hash_res;
    ++reload_count_;

    // 5. Recreate instances and restore serialized state.
    for (const SavedState& st : saved_states) {
        void* new_inst = desc_->create_instance(host_api_, host_ctx_, st.entity_packed);
        if (!new_inst) {
            // Roll back any already-recreated instances and unload cleanly so nothing leaks.
            for (InstanceSlot& slot : instances_) {
                if (slot.alive && slot.ptr) {
                    desc_->destroy_instance(slot.ptr);
                    slot.ptr = nullptr;
                }
                slot.alive = false;
            }
            unload();
            return std::unexpected(make_error(ErrorCode::ScriptError,
                "create_instance failed during hot-reload of: " + target_path.string()));
        }

        if (!st.bytes.empty()) {
            if (!desc_->deserialize_state ||
                !desc_->deserialize_state(new_inst, st.bytes.data(), st.bytes.size())) {
                desc_->destroy_instance(new_inst);
                for (InstanceSlot& slot : instances_) {
                    if (slot.alive && slot.ptr) {
                        desc_->destroy_instance(slot.ptr);
                        slot.ptr = nullptr;
                    }
                    slot.alive = false;
                }
                unload();
                return std::unexpected(make_error(ErrorCode::ScriptError,
                    "deserialize_state failed during hot-reload of: " + target_path.string()));
            }
        } else if (desc_->on_init) {
            desc_->on_init(new_inst);
        }

        instances_[st.slot_idx].ptr = new_inst;
    }

    log_info("Scripting", "Hot-reloaded module '{}' (reload #{})",
             target_path.filename().string(), reload_count_);
    return {};
}

Result<bool> ScriptModuleHost::poll_reload() {
    if (!is_loaded() || !is_dynamic() || module_path_.empty()) {
        return false;
    }

    std::error_code ec;
    if (!std::filesystem::exists(module_path_, ec) ||
        !std::filesystem::is_regular_file(module_path_, ec)) {
        return false;
    }

    const auto mtime = std::filesystem::last_write_time(module_path_, ec);
    if (ec) {
        return false;
    }

    auto hash_res = hash_file_fnv1a(module_path_);
    if (!hash_res) {
        // Ignore transient write state if file is temporarily empty while being written.
        return false;
    }

    if (mtime == last_mtime_ && *hash_res == content_hash_) {
        return false;
    }

    if (*hash_res == content_hash_) {
        last_mtime_ = mtime;
        return false;
    }

    if (auto st = reload_internal(module_path_); !st) {
        return std::unexpected(st.error());
    }
    return true;
}

int32_t ScriptModuleHost::resolve_index(uint32_t handle) const noexcept {
    if (handle == UINT32_MAX) {
        return -1;
    }
    const uint32_t idx = handle & kIndexMask;
    const uint32_t gen = handle >> kIndexBits;
    if (idx >= instances_.size()) {
        return -1;
    }
    const InstanceSlot& slot = instances_[idx];
    if (!slot.alive || slot.generation != gen) {
        return -1;
    }
    return static_cast<int32_t>(idx);
}

Result<uint32_t> ScriptModuleHost::create_instance(uint64_t entity_packed) {
    if (!is_loaded()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot create instance from unloaded ScriptModuleHost"));
    }

    void* ptr = desc_->create_instance(host_api_, host_ctx_, entity_packed);
    if (!ptr) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Module create_instance returned null"));
    }
    if (desc_->on_init) {
        desc_->on_init(ptr);
    }

    uint32_t idx = 0;
    if (!free_indices_.empty()) {
        idx = free_indices_.back();
        free_indices_.pop_back();
    } else {
        if (instances_.size() >= kIndexMask) {
            desc_->destroy_instance(ptr);
            return std::unexpected(make_error(ErrorCode::OutOfMemory,
                "Exceeded maximum script instance capacity"));
        }
        idx = static_cast<uint32_t>(instances_.size());
        instances_.push_back(InstanceSlot{});
    }

    InstanceSlot& slot = instances_[idx];
    slot.ptr = ptr;
    slot.entity_packed = entity_packed;
    slot.alive = true;
    if (slot.generation == 0) {
        slot.generation = 1;
    }
    return pack_handle(idx, slot.generation);
}

void ScriptModuleHost::destroy_instance(uint32_t handle) noexcept {
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    InstanceSlot& slot = instances_[static_cast<uint32_t>(idx)];
    if (desc_ && desc_->destroy_instance && slot.ptr) {
        desc_->destroy_instance(slot.ptr);
    }
    slot.ptr = nullptr;
    slot.entity_packed = STRATUM_SCRIPT_NULL_ENTITY;
    slot.alive = false;
    ++slot.generation;
    if (slot.generation == 0) {
        slot.generation = 1;
    }
    free_indices_.push_back(static_cast<uint32_t>(idx));
}

void ScriptModuleHost::update_instance(uint32_t handle, float dt) {
    if (!desc_ || !desc_->on_update) {
        return;
    }
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return;
    }
    const InstanceSlot& slot = instances_[static_cast<uint32_t>(idx)];
    if (slot.ptr) {
        desc_->on_update(slot.ptr, dt);
    }
}

void ScriptModuleHost::update_all(float dt) {
    if (!desc_ || !desc_->on_update) {
        return;
    }
    for (size_t i = 0; i < instances_.size(); ++i) {
        const InstanceSlot& slot = instances_[i];
        if (slot.alive && slot.ptr) {
            desc_->on_update(slot.ptr, dt);
        }
    }
}

bool ScriptModuleHost::is_valid_instance(uint32_t handle) const noexcept {
    return resolve_index(handle) >= 0;
}

Result<std::vector<uint8_t>> ScriptModuleHost::serialize_instance_state(uint32_t handle) const {
    if (!is_loaded()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot serialize state from unloaded ScriptModuleHost"));
    }
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Invalid native script instance handle for serialize_instance_state"));
    }
    const InstanceSlot& slot = instances_[static_cast<uint32_t>(idx)];
    std::vector<uint8_t> out;
    if (!slot.ptr || !desc_->serialize_state) {
        return out;
    }

    ScriptingVector<uint8_t> scratch(4096u);
    size_t needed = desc_->serialize_state(slot.ptr, scratch.data(), scratch.size());
    if (needed > kMaxSerializedStateBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Serialized native script state exceeds maximum allowed size"));
    }
    if (needed > scratch.size()) {
        scratch.resize(needed);
        needed = desc_->serialize_state(slot.ptr, scratch.data(), scratch.size());
        if (needed > scratch.size()) {
            return std::unexpected(make_error(ErrorCode::ScriptError,
                "Native script serialize_state reported inconsistent required size"));
        }
    }
    if (needed > 0) {
        out.assign(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(needed));
    }
    return out;
}

Status ScriptModuleHost::deserialize_instance_state(uint32_t handle, std::span<const uint8_t> bytes) {
    if (!is_loaded()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
            "Cannot deserialize state into unloaded ScriptModuleHost"));
    }
    const int32_t idx = resolve_index(handle);
    if (idx < 0) {
        return std::unexpected(make_error(ErrorCode::NotFound,
            "Invalid native script instance handle for deserialize_instance_state"));
    }
    if (bytes.size() > kMaxSerializedStateBytes) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
            "Native script state payload exceeds maximum allowed size"));
    }
    InstanceSlot& slot = instances_[static_cast<uint32_t>(idx)];
    if (!slot.ptr) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Native script instance pointer is null"));
    }
    if (bytes.empty()) {
        return {};
    }
    if (!desc_->deserialize_state) {
        return std::unexpected(make_error(ErrorCode::Unsupported,
            "Native script module does not implement deserialize_state"));
    }
    if (!desc_->deserialize_state(slot.ptr, bytes.data(), bytes.size())) {
        return std::unexpected(make_error(ErrorCode::ScriptError,
            "Native script module deserialize_state rejected saved buffer"));
    }
    return {};
}

size_t ScriptModuleHost::live_instance_count() const noexcept {
    size_t count = 0;
    for (const InstanceSlot& slot : instances_) {
        if (slot.alive) {
            ++count;
        }
    }
    return count;
}

} // namespace stratum::scripting
