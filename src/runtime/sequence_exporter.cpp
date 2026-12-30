#include "stratum/runtime/sequence_exporter.hpp"

#include "stratum/assets/texture.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"
#include "stratum/runtime/engine_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <fstream>

namespace stratum::runtime {

namespace {

[[nodiscard]] std::string format_tc(float time_sec, uint32_t fps) {
    const uint32_t safe_fps = std::clamp(fps, 1u, 240u);
    const double t = (std::isfinite(time_sec) && time_sec > 0.0f) ? static_cast<double>(time_sec) : 0.0;
    const uint64_t total_frames = static_cast<uint64_t>(std::llround(t * static_cast<double>(safe_fps)));
    const uint64_t ff = total_frames % static_cast<uint64_t>(safe_fps);
    const uint64_t total_secs = total_frames / static_cast<uint64_t>(safe_fps);
    const uint64_t ss = total_secs % 60ULL;
    const uint64_t mm = total_secs / 60ULL;
    return std::format("{:02}:{:02}:{:02}", mm, ss, ff);
}

[[nodiscard]] std::string hex_u64(uint64_t v) {
    return std::format("0x{:016x}", v);
}

[[nodiscard]] Status write_atomic_text(const std::filesystem::path& path, std::string_view content) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed to create output directory: " + ec.message()));
        }
    }
    static std::atomic<uint64_t> tmp_seq{0u};
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(core::os_pid()) + "." +
           std::to_string(tmp_seq.fetch_add(1u, std::memory_order_relaxed));
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError, "Failed to open temp file: " + tmp.string()));
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return std::unexpected(make_error(ErrorCode::IoError, "Failed writing temp file: " + tmp.string()));
        }
    }
    if (auto rep = core::os_atomic_replace_file(tmp, path); !rep) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return rep;
    }
    return {};
}

} // namespace

scene::JsonValue sequence_export_report_to_json(const SequenceExportReport& report) {
    scene::JsonValue root = scene::JsonValue::make_object();
    root.set("scene_name", report.scene_name);
    root.set("sequence_name", report.sequence_name);
    root.set("backend", report.backend_name);
    root.set("width", report.width);
    root.set("height", report.height);
    root.set("fps", report.fps);
    root.set("warmup_frames", report.warmup_frames);
    root.set("start_sec", static_cast<double>(report.start_sec));
    root.set("end_sec", static_cast<double>(report.end_sec));
    root.set("sequence_hash", hex_u64(report.sequence_hash));
    root.set("combined_frames_hash", hex_u64(report.combined_frames_hash));
    root.set("frame_count", static_cast<uint64_t>(report.frames.size()));
    root.set("out_dir", report.out_dir.generic_string());
    if (!report.manifest_path.empty()) {
        root.set("manifest_path", report.manifest_path.generic_string());
    }

    scene::JsonValue jframes = scene::JsonValue::make_array();
    for (const SequenceExportFrameRecord& f : report.frames) {
        scene::JsonValue jf = scene::JsonValue::make_object();
        jf.set("frame_index", f.frame_index);
        jf.set("time_sec", static_cast<double>(f.time_sec));
        jf.set("timecode", f.timecode);
        jf.set("filename", f.filename);
        jf.set("rgba_fnv1a64", hex_u64(f.rgba_fnv1a64));
        jf.set("state_hash", hex_u64(f.state_hash));
        jf.set("active_subtitles", f.active_subtitles);
        jframes.push_back(std::move(jf));
    }
    root.set("frames", std::move(jframes));
    return root;
}

Result<SequenceExportReport> export_sequence_frames(const SequenceExportConfig& config) {
    if (config.scene_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence requires scene_path"));
    }
    if (!config.sequence_doc.has_value() && config.sequence_path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence requires sequence_path or sequence_doc"));
    }
    if (config.out_dir.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence requires out_dir"));
    }
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence width and height must be non-zero"));
    }
    if (config.fps == 0u || config.fps > 240u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence fps must be in [1..240]"));
    }
    if (!std::isfinite(config.start_sec) || config.start_sec < 0.0f) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence start_sec must be finite and >= 0"));
    }

    scene::SequenceDocument seq_doc{};
    std::string seq_uri;
    if (config.sequence_doc.has_value()) {
        seq_doc = *config.sequence_doc;
        if (auto vst = scene::validate_sequence(seq_doc); !vst) {
            return std::unexpected(vst.error());
        }
        seq_uri = config.sequence_path.generic_string();
    } else {
        auto loaded = scene::load_stseq(config.sequence_path);
        if (!loaded) {
            return std::unexpected(loaded.error());
        }
        seq_doc = std::move(*loaded);
        seq_uri = config.sequence_path.generic_string();
    }

    const float start_sec = std::clamp(config.start_sec, 0.0f, seq_doc.duration_sec);
    const float end_sec = (config.end_sec < 0.0f)
        ? seq_doc.duration_sec
        : std::clamp(config.end_sec, 0.0f, seq_doc.duration_sec);
    if (!std::isfinite(end_sec) || end_sec < start_sec) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "render-sequence end_sec must be >= start_sec"));
    }

    std::error_code dir_ec;
    std::filesystem::create_directories(config.out_dir, dir_ec);
    if (dir_ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to create sequence export out_dir: " + dir_ec.message()));
    }

    const double step_dt_d = 1.0 / static_cast<double>(config.fps);
    const float step_dt = static_cast<float>(step_dt_d);

    uint32_t total_frames = 1u;
    if (end_sec > start_sec) {
        const double span_frames = static_cast<double>(end_sec - start_sec) * static_cast<double>(config.fps);
        total_frames = static_cast<uint32_t>(std::floor(span_frames + 1e-5)) + 1u;
    }
    if (config.max_frames > 0u) {
        total_frames = std::min(total_frames, config.max_frames);
    }
    total_frames = std::clamp(total_frames, 1u, 100000u);

    EngineRuntime rt;
    RuntimeConfig rcfg{};
    rcfg.backend = config.backend;
    rcfg.device_selection = config.device_selection;
    rcfg.headless = true;
    rcfg.enable_renderer = true;
    rcfg.width = config.width;
    rcfg.height = config.height;
    rcfg.nextgen = config.nextgen;
    rcfg.enable_atmosphere = config.enable_atmosphere;
    rcfg.enable_volumetric_clouds = config.enable_volumetric_clouds;
    rcfg.enable_cloth_hair = config.enable_cloth_hair;
    rcfg.enable_validation = config.enable_validation;
    rcfg.require_validation = config.require_validation;
    rcfg.enable_sync_validation = config.enable_sync_validation;
    rcfg.enable_audio = false;
    rcfg.headless_audio = true;
    rcfg.enable_animation = true;
    rcfg.enable_ai = true;
    rcfg.enable_scripts = true;
    rcfg.enable_ui = true;
    rcfg.enable_particles = true;
    rcfg.software_render_interval = 1u;
    rcfg.clock.fixed_dt = step_dt_d;
    rcfg.clock.max_substeps = 4u;
    rcfg.rng_seed = config.rng_seed;
    rcfg.scene_path = config.scene_path;
    rcfg.plugin_paths = config.plugin_paths;

    if (auto st = rt.init(rcfg); !st) {
        return std::unexpected(st.error());
    }

    // Load our explicit sequence (replacing any scene intro_sequence cleanly)
    rt.stop_sequence();
    if (auto st = rt.load_sequence_document(seq_doc, seq_uri); !st) {
        rt.shutdown();
        return std::unexpected(st.error());
    }

    SequenceExportReport report{};
    report.scene_name = rt.scene_doc().name;
    report.sequence_name = seq_doc.name;
    report.backend_name = std::string(rt.active_backend_name());
    report.width = config.width;
    report.height = config.height;
    report.fps = config.fps;
    report.warmup_frames = config.warmup_frames;
    report.start_sec = start_sec;
    report.end_sec = end_sec;
    report.sequence_hash = scene::compute_sequence_hash(seq_doc);
    report.out_dir = config.out_dir;
    report.frames.reserve(total_frames);

    // Warmup frames at exact start_sec so temporal buffers/pipelines converge identically on every repeat run
    for (uint32_t w = 0u; w < config.warmup_frames; ++w) {
        if (auto st = rt.seek_sequence(start_sec, false); !st) {
            rt.shutdown();
            return std::unexpected(st.error());
        }
        if (auto sr = rt.step_frame(step_dt); !sr) {
            rt.shutdown();
            return std::unexpected(sr.error());
        }
    }

    std::vector<uint8_t> rgba8;
    uint64_t combined_hash = kFnv1a64OffsetBasis;

    for (uint32_t fi = 0u; fi < total_frames; ++fi) {
        const double td = static_cast<double>(start_sec) + static_cast<double>(fi) * step_dt_d;
        const float frame_t = std::min(end_sec, static_cast<float>(td));
        if (auto st = rt.seek_sequence(frame_t, true); !st) {
            rt.shutdown();
            return std::unexpected(st.error());
        }
        if (auto sr = rt.step_frame(step_dt); !sr) {
            rt.shutdown();
            return std::unexpected(sr.error());
        }

        uint32_t out_w = 0u;
        uint32_t out_h = 0u;
        rgba8.clear();
        if (auto st = rt.readback_rgba8(rgba8, out_w, out_h); !st) {
            rt.shutdown();
            return std::unexpected(st.error());
        }
        if (out_w != config.width || out_h != config.height ||
            rgba8.size() != static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4u) {
            rt.shutdown();
            return std::unexpected(make_error(
                ErrorCode::IoError, "Unexpected frame readback dimensions during sequence export"));
        }

        const uint64_t px_hash = hash_bytes(rgba8.data(), rgba8.size());
        combined_hash = hash_combine(combined_hash, px_hash);

        const uint32_t one_based = fi + 1u;
        const std::string fname = std::format("frame_{:06}.png", one_based);
        assets::TextureData tex{};
        tex.width = out_w;
        tex.height = out_h;
        tex.mip_levels = 1u;
        tex.srgb = true;
        tex.format = assets::TextureFormat::RGBA8;
        tex.rgba8 = rgba8;
        if (auto pst = assets::save_png(config.out_dir / fname, tex); !pst) {
            rt.shutdown();
            return std::unexpected(pst.error());
        }

        SequenceExportFrameRecord rec{};
        rec.frame_index = one_based;
        rec.time_sec = frame_t;
        rec.timecode = format_tc(frame_t, config.fps);
        rec.filename = fname;
        rec.rgba_fnv1a64 = px_hash;
        rec.state_hash = rt.sequence_player().compute_state_hash();
        rec.active_subtitles = static_cast<uint32_t>(rt.sequence_player().active_subtitles().size());
        report.frames.push_back(std::move(rec));
    }

    report.combined_frames_hash = combined_hash;
#if !defined(STRATUM_NO_VULKAN)
    if (config.enable_validation && rt.renderer().is_initialized() &&
        rt.renderer().active_backend() == rhi::RhiBackendKind::Vulkan) {
        if (auto vst = rt.renderer().context().check_validation_errors(); !vst) {
            rt.shutdown();
            return std::unexpected(vst.error());
        }
    }
#endif
    rt.shutdown();

    if (config.write_manifest) {
        report.manifest_path = config.out_dir / "manifest.json";
        const std::string json_text = scene::dump_json(sequence_export_report_to_json(report), 2) + "\n";
        if (auto st = write_atomic_text(report.manifest_path, json_text); !st) {
            return std::unexpected(st.error());
        }
    }

    return report;
}

} // namespace stratum::runtime
