#include "stratum/network/transport.hpp"

#include "stratum/core/hash.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <winsock2.h>
    #include <ws2tcpip.h>
#else
    #include <arpa/inet.h>
    #include <cerrno>
    #include <fcntl.h>
    #include <netinet/in.h>
    #include <sys/socket.h>
    #include <unistd.h>
#endif

namespace stratum::network {

namespace {

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidNativeSocket = INVALID_SOCKET;
using SockLen = int;
constexpr DWORD kSioUdpConnReset = _WSAIOW(IOC_VENDOR, 12); // SIO_UDP_CONNRESET; the header for it depends on the SDK

std::mutex g_wsa_mutex;
uint32_t g_wsa_refcount = 0;

Status acquire_winsock() {
    std::lock_guard<std::mutex> lock(g_wsa_mutex);
    if (g_wsa_refcount == 0) {
        WSADATA wsa_data{};
        const int rc = ::WSAStartup(MAKEWORD(2, 2), &wsa_data);
        if (rc != 0) {
            return std::unexpected(make_error(
                ErrorCode::NetworkError,
                "WSAStartup failed with code " + std::to_string(rc)));
        }
    }
    ++g_wsa_refcount;
    return {};
}

void release_winsock() noexcept {
    std::lock_guard<std::mutex> lock(g_wsa_mutex);
    if (g_wsa_refcount > 0) {
        --g_wsa_refcount;
        if (g_wsa_refcount == 0) {
            (void)::WSACleanup();
        }
    }
}

std::string last_socket_error_string() {
    return "Winsock error " + std::to_string(::WSAGetLastError());
}

NativeSocket to_native_socket(intptr_t h) noexcept {
    return (h == -1) ? INVALID_SOCKET : static_cast<NativeSocket>(h);
}

intptr_t from_native_socket(NativeSocket s) noexcept {
    return (s == INVALID_SOCKET) ? -1 : static_cast<intptr_t>(s);
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidNativeSocket = -1;
using SockLen = socklen_t;

std::string last_socket_error_string() {
    return std::strerror(errno);
}

NativeSocket to_native_socket(intptr_t h) noexcept {
    return static_cast<NativeSocket>(h);
}

intptr_t from_native_socket(NativeSocket s) noexcept {
    return static_cast<intptr_t>(s);
}
#endif

bool to_sockaddr(const NetAddress& addr, sockaddr_storage& out_ss, SockLen& out_len) noexcept {
    std::memset(&out_ss, 0, sizeof(out_ss));
    if (addr.family == AddressFamily::IPv4) {
        auto* sin = reinterpret_cast<sockaddr_in*>(&out_ss);
        sin->sin_family = AF_INET;
        sin->sin_port = htons(addr.port);
        std::memcpy(&sin->sin_addr, addr.bytes.data(), 4);
        out_len = static_cast<SockLen>(sizeof(sockaddr_in));
        return true;
    }
    auto* sin6 = reinterpret_cast<sockaddr_in6*>(&out_ss);
    sin6->sin6_family = AF_INET6;
    sin6->sin6_port = htons(addr.port);
    std::memcpy(&sin6->sin6_addr, addr.bytes.data(), 16);
    out_len = static_cast<SockLen>(sizeof(sockaddr_in6));
    return true;
}

bool from_sockaddr(const sockaddr_storage& ss, NetAddress& out_addr) noexcept {
    if (ss.ss_family == AF_INET) {
        const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
        out_addr = NetAddress{};
        out_addr.family = AddressFamily::IPv4;
        std::memcpy(out_addr.bytes.data(), &sin->sin_addr, 4);
        out_addr.port = ntohs(sin->sin_port);
        return true;
    }
    if (ss.ss_family == AF_INET6) {
        const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        out_addr = NetAddress{};
        out_addr.family = AddressFamily::IPv6;
        std::memcpy(out_addr.bytes.data(), &sin6->sin6_addr, 16);
        out_addr.port = ntohs(sin6->sin6_port);
        return true;
    }
    return false;
}

} // namespace

NetAddress NetAddress::loopback_v4(uint16_t port) noexcept {
    NetAddress addr;
    addr.family = AddressFamily::IPv4;
    addr.bytes[0] = 127;
    addr.bytes[1] = 0;
    addr.bytes[2] = 0;
    addr.bytes[3] = 1;
    addr.port = port;
    return addr;
}

NetAddress NetAddress::any_v4(uint16_t port) noexcept {
    NetAddress addr;
    addr.family = AddressFamily::IPv4;
    addr.port = port;
    return addr;
}

NetAddress NetAddress::loopback_v6(uint16_t port) noexcept {
    NetAddress addr;
    addr.family = AddressFamily::IPv6;
    addr.bytes[15] = 1;
    addr.port = port;
    return addr;
}

NetAddress NetAddress::any_v6(uint16_t port) noexcept {
    NetAddress addr;
    addr.family = AddressFamily::IPv6;
    addr.port = port;
    return addr;
}

Result<NetAddress> NetAddress::parse(std::string_view host, uint16_t port) {
    if (host.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty host address"));
    }
    if (host == "localhost") {
        return loopback_v4(port);
    }

    std::string host_str(host);
    NetAddress out;
    out.port = port;

    in_addr v4{};
    if (::inet_pton(AF_INET, host_str.c_str(), &v4) == 1) {
        out.family = AddressFamily::IPv4;
        std::memcpy(out.bytes.data(), &v4, 4);
        return out;
    }

    in6_addr v6{};
    if (::inet_pton(AF_INET6, host_str.c_str(), &v6) == 1) {
        out.family = AddressFamily::IPv6;
        std::memcpy(out.bytes.data(), &v6, 16);
        return out;
    }

    return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid IPv4/IPv6 host string"));
}

std::string NetAddress::to_string() const {
    char buf[INET6_ADDRSTRLEN]{};
    if (family == AddressFamily::IPv4) {
        ::inet_ntop(AF_INET, bytes.data(), buf, sizeof(buf));
        return std::string(buf) + ":" + std::to_string(port);
    }
    ::inet_ntop(AF_INET6, bytes.data(), buf, sizeof(buf));
    return "[" + std::string(buf) + "]:" + std::to_string(port);
}

size_t NetAddressHash::operator()(const NetAddress& a) const noexcept {
    uint64_t h = hash_bytes(a.bytes.data(), a.family == AddressFamily::IPv4 ? 4u : 16u);
    h = hash_combine(h, static_cast<uint64_t>(a.family));
    h = hash_combine(h, static_cast<uint64_t>(a.port));
    return static_cast<size_t>(h);
}

// --- UdpTransport ---

UdpTransport::~UdpTransport() {
    close();
}

UdpTransport::UdpTransport(UdpTransport&& other) noexcept
    : socket_fd_(other.socket_fd_),
      platform_init_held_(other.platform_init_held_),
      local_addr_(other.local_addr_) {
    other.socket_fd_ = -1;
    other.platform_init_held_ = false;
    other.local_addr_ = NetAddress{};
}

UdpTransport& UdpTransport::operator=(UdpTransport&& other) noexcept {
    if (this != &other) {
        close();
        socket_fd_ = other.socket_fd_;
        platform_init_held_ = other.platform_init_held_;
        local_addr_ = other.local_addr_;
        other.socket_fd_ = -1;
        other.platform_init_held_ = false;
        other.local_addr_ = NetAddress{};
    }
    return *this;
}

Status UdpTransport::bind(const NetAddress& addr) {
    close();

#if defined(_WIN32)
    if (auto st = acquire_winsock(); !st) {
        return st;
    }
    platform_init_held_ = true;
#endif

    const int domain = (addr.family == AddressFamily::IPv6) ? AF_INET6 : AF_INET;
#if defined(_WIN32)
    NativeSocket sock = ::socket(domain, SOCK_DGRAM, IPPROTO_UDP);
    if (sock == kInvalidNativeSocket) {
        const std::string err = last_socket_error_string();
        close();
        return std::unexpected(make_error(ErrorCode::NetworkError, "socket() failed: " + err));
    }
    u_long nonblock = 1;
    if (::ioctlsocket(sock, FIONBIO, &nonblock) != 0) {
        const std::string err = last_socket_error_string();
        ::closesocket(sock);
        close();
        return std::unexpected(make_error(ErrorCode::NetworkError, "ioctlsocket(FIONBIO) failed: " + err));
    }
    // By default, a datagram sent to a closed port makes a later recvfrom() on this socket fail. Peers leave at any
    // time, and a server has to keep reading the others. recv() skips these errors where the option is missing.
    {
        BOOL report_reset = FALSE;
        DWORD returned = 0u;
        (void)::WSAIoctl(sock, kSioUdpConnReset, &report_reset, static_cast<DWORD>(sizeof(report_reset)),
                         nullptr, 0u, &returned, nullptr, nullptr);
    }
    if (domain == AF_INET6) {
        const int v6only = 1;
        (void)::setsockopt(sock, IPPROTO_IPV6, IPV6_V6ONLY,
                           reinterpret_cast<const char*>(&v6only), static_cast<int>(sizeof(v6only)));
    }
    // Best-effort 2 MiB socket buffers so 64-128+ concurrent UDP clients avoid kernel queue drops.
    {
        const int sock_buf_bytes = 2 * 1024 * 1024;
        (void)::setsockopt(sock, SOL_SOCKET, SO_RCVBUF,
                           reinterpret_cast<const char*>(&sock_buf_bytes), static_cast<int>(sizeof(sock_buf_bytes)));
        (void)::setsockopt(sock, SOL_SOCKET, SO_SNDBUF,
                           reinterpret_cast<const char*>(&sock_buf_bytes), static_cast<int>(sizeof(sock_buf_bytes)));
    }
#else
#if defined(SOCK_NONBLOCK) && defined(SOCK_CLOEXEC)
    NativeSocket sock = ::socket(domain, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, IPPROTO_UDP);
#else
    // macOS and iOS cannot set these flags when the socket is created.
    NativeSocket sock = ::socket(domain, SOCK_DGRAM, IPPROTO_UDP);
#endif
    if (sock == kInvalidNativeSocket) {
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "socket() failed: " + last_socket_error_string()));
    }
#if !defined(SOCK_NONBLOCK) || !defined(SOCK_CLOEXEC)
    if (::fcntl(sock, F_SETFL, O_NONBLOCK) != 0 || ::fcntl(sock, F_SETFD, FD_CLOEXEC) != 0) {
        const std::string err = last_socket_error_string();
        ::close(sock);
        return std::unexpected(make_error(ErrorCode::NetworkError, "fcntl() failed: " + err));
    }
#endif
    if (domain == AF_INET6) {
        const int v6only = 1;
        (void)::setsockopt(sock, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
    }
    // Best-effort 2 MiB socket buffers so 64-128+ concurrent UDP clients avoid kernel queue drops.
    {
        const int sock_buf_bytes = 2 * 1024 * 1024;
        (void)::setsockopt(sock, SOL_SOCKET, SO_RCVBUF, &sock_buf_bytes, sizeof(sock_buf_bytes));
        (void)::setsockopt(sock, SOL_SOCKET, SO_SNDBUF, &sock_buf_bytes, sizeof(sock_buf_bytes));
    }
#endif

    sockaddr_storage ss{};
    SockLen ss_len = 0;
    to_sockaddr(addr, ss, ss_len);
    if (::bind(sock, reinterpret_cast<const sockaddr*>(&ss), ss_len) != 0) {
        const std::string err = last_socket_error_string();
#if defined(_WIN32)
        ::closesocket(sock);
        close();
#else
        ::close(sock);
#endif
        return std::unexpected(make_error(ErrorCode::NetworkError, "bind() failed: " + err));
    }

    socket_fd_ = from_native_socket(sock);
    if (auto st = refresh_local_address(); !st) {
        close();
        return st;
    }
    return {};
}

Status UdpTransport::open(AddressFamily family) {
    return bind(family == AddressFamily::IPv6 ? NetAddress::any_v6(0) : NetAddress::any_v4(0));
}

Status UdpTransport::refresh_local_address() noexcept {
    if (socket_fd_ == -1) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Socket not open"));
    }
    sockaddr_storage ss{};
    SockLen ss_len = static_cast<SockLen>(sizeof(ss));
    if (::getsockname(to_native_socket(socket_fd_), reinterpret_cast<sockaddr*>(&ss), &ss_len) != 0) {
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "getsockname() failed: " + last_socket_error_string()));
    }
    if (!from_sockaddr(ss, local_addr_)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Unsupported socket address family"));
    }
    return {};
}

Status UdpTransport::send(const NetAddress& dst, std::span<const uint8_t> data) {
    if (socket_fd_ == -1) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "UdpTransport is closed"));
    }
    sockaddr_storage ss{};
    SockLen ss_len = 0;
    to_sockaddr(dst, ss, ss_len);

#if defined(_WIN32)
    const int sent = ::sendto(
        to_native_socket(socket_fd_),
        data.empty() ? "" : reinterpret_cast<const char*>(data.data()),
        static_cast<int>(data.size()),
        0,
        reinterpret_cast<const sockaddr*>(&ss),
        ss_len);
    if (sent == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        if (err == WSAEWOULDBLOCK) {
            return {};
        }
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          "sendto() failed: Winsock error " + std::to_string(err)));
    }
#else
    const ssize_t sent = ::sendto(
        to_native_socket(socket_fd_),
        data.empty() ? "" : reinterpret_cast<const void*>(data.data()),
        data.size(),
        0,
        reinterpret_cast<const sockaddr*>(&ss),
        ss_len);
    if (sent < 0) {
        const int err = errno;
        if (err == EAGAIN || (EWOULDBLOCK != EAGAIN && err == EWOULDBLOCK)) {
            return {};
        }
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          std::string("sendto() failed: ") + std::strerror(err)));
    }
#endif
    return {};
}

Result<size_t> UdpTransport::recv(NetAddress& out_src, std::span<uint8_t> out_buf) {
    if (socket_fd_ == -1) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "UdpTransport is closed"));
    }
    if (out_buf.empty()) {
        return size_t{0};
    }

    sockaddr_storage ss{};
    SockLen ss_len = static_cast<SockLen>(sizeof(ss));
#if defined(_WIN32)
    int n = SOCKET_ERROR;
    constexpr int kMaxSkippedErrors = 256;
    for (int i = 0; i < kMaxSkippedErrors && n == SOCKET_ERROR; ++i) {
        ss_len = static_cast<SockLen>(sizeof(ss));
        n = ::recvfrom(
            to_native_socket(socket_fd_),
            reinterpret_cast<char*>(out_buf.data()),
            static_cast<int>(out_buf.size()),
            0,
            reinterpret_cast<sockaddr*>(&ss),
            &ss_len);
        if (n != SOCKET_ERROR) {
            break;
        }
        const int err = ::WSAGetLastError();
        if (err == WSAEMSGSIZE) {
            n = static_cast<int>(out_buf.size()); // the datagram was cut to the buffer size, which POSIX does silently
        } else if (err == WSAEWOULDBLOCK) {
            return size_t{0};
        } else if (err != WSAECONNRESET && err != WSAENETRESET) { // those two are about an earlier send
            return std::unexpected(make_error(ErrorCode::NetworkError,
                                              "recvfrom() failed: Winsock error " + std::to_string(err)));
        }
    }
    if (n == SOCKET_ERROR) {
        return size_t{0};
    }
#else
    const ssize_t n = ::recvfrom(
        to_native_socket(socket_fd_),
        out_buf.data(),
        out_buf.size(),
        0,
        reinterpret_cast<sockaddr*>(&ss),
        &ss_len);
    if (n < 0) {
        const int err = errno;
        if (err == EAGAIN || (EWOULDBLOCK != EAGAIN && err == EWOULDBLOCK)) {
            return size_t{0};
        }
        return std::unexpected(make_error(ErrorCode::NetworkError,
                                          std::string("recvfrom() failed: ") + std::strerror(err)));
    }
#endif
    if (!from_sockaddr(ss, out_src)) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "Unknown peer sockaddr family"));
    }
    return static_cast<size_t>(n);
}

void UdpTransport::close() noexcept {
    if (socket_fd_ != -1) {
#if defined(_WIN32)
        ::closesocket(to_native_socket(socket_fd_));
#else
        ::close(to_native_socket(socket_fd_));
#endif
        socket_fd_ = -1;
    }
#if defined(_WIN32)
    if (platform_init_held_) {
        release_winsock();
        platform_init_held_ = false;
    }
#else
    platform_init_held_ = false;
#endif
    local_addr_ = NetAddress{};
}

// --- LoopbackHub ---

LoopbackHub::~LoopbackHub() {
    std::lock_guard<std::mutex> lock(mutex_);
    endpoints_.clear();
}

std::unique_ptr<LoopbackTransport> LoopbackHub::create_endpoint(const NetAddress& addr,
                                                                const LoopbackConfig& cfg) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EndpointState state;
        state.config = cfg;
        state.rng.seed(cfg.seed ^ NetAddressHash{}(addr));
        state.open = true;
        endpoints_.insert_or_assign(addr, std::move(state));
    }
    return std::unique_ptr<LoopbackTransport>(new LoopbackTransport(shared_from_this(), addr));
}

void LoopbackHub::advance_time(double dt_sec) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (dt_sec > 0.0) {
        now_sec_ += dt_sec;
    }
}

void LoopbackHub::set_time(double now_sec) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    now_sec_ = now_sec;
}

double LoopbackHub::now_sec() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return now_sec_;
}

void LoopbackHub::set_config(const NetAddress& addr, const LoopbackConfig& cfg) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = endpoints_.find(addr);
    if (it != endpoints_.end()) {
        it->second.config = cfg;
        it->second.rng.seed(cfg.seed ^ NetAddressHash{}(addr));
    }
}

Status LoopbackHub::enqueue_packet(const NetAddress& src,
                                   const NetAddress& dst,
                                   std::span<const uint8_t> data) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = endpoints_.find(dst);
    if (it == endpoints_.end() || !it->second.open) {
        return {}; // UDP semantics: unreachable destination silently drops
    }
    EndpointState& ep = it->second;
    ++ep.packets_sent;

    if (ep.config.drop_rate > 0.0f) {
        if (ep.rng.next_f32() < ep.config.drop_rate) {
            ++ep.packets_dropped;
            return {};
        }
    }

    double delay = std::max(0.0, ep.config.base_latency_sec);
    if (ep.config.jitter_sec > 0.0) {
        const double j = static_cast<double>(ep.rng.next_f32()) * ep.config.jitter_sec;
        delay += j;
    }

    QueuedPacket pkt;
    pkt.src = src;
    pkt.deliver_time_sec = now_sec_ + delay;
    pkt.order_id = next_order_id_++;
    pkt.data.assign(data.begin(), data.end());
    ep.inbox.push_back(std::move(pkt));
    return {};
}

Result<size_t> LoopbackHub::pop_packet(const NetAddress& dst,
                                       NetAddress& out_src,
                                       std::span<uint8_t> out_buf) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = endpoints_.find(dst);
    if (it == endpoints_.end() || !it->second.open) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "LoopbackTransport is closed"));
    }

    EndpointState& ep = it->second;
    size_t best_idx = ep.inbox.size();
    for (size_t i = 0; i < ep.inbox.size(); ++i) {
        if (ep.inbox[i].deliver_time_sec <= now_sec_ + 1e-12) {
            if (best_idx == ep.inbox.size() ||
                ep.inbox[i].deliver_time_sec < ep.inbox[best_idx].deliver_time_sec ||
                (ep.inbox[i].deliver_time_sec == ep.inbox[best_idx].deliver_time_sec &&
                 ep.inbox[i].order_id < ep.inbox[best_idx].order_id)) {
                best_idx = i;
            }
        }
    }

    if (best_idx == ep.inbox.size()) {
        return size_t{0};
    }

    QueuedPacket pkt = std::move(ep.inbox[best_idx]);
    ep.inbox.erase(ep.inbox.begin() + static_cast<std::ptrdiff_t>(best_idx));

    out_src = pkt.src;
    const size_t copy_len = std::min(out_buf.size(), pkt.data.size());
    if (copy_len > 0) {
        std::memcpy(out_buf.data(), pkt.data.data(), copy_len);
    }
    return copy_len;
}

void LoopbackHub::close_endpoint(const NetAddress& addr) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    endpoints_.erase(addr);
}

// --- LoopbackTransport ---

LoopbackTransport::LoopbackTransport(std::shared_ptr<LoopbackHub> hub, NetAddress local_addr) noexcept
    : hub_(std::move(hub)), local_addr_(local_addr), open_(true) {}

LoopbackTransport::~LoopbackTransport() {
    close();
}

LoopbackTransport::LoopbackTransport(LoopbackTransport&& other) noexcept
    : hub_(std::move(other.hub_)),
      local_addr_(other.local_addr_),
      peer_addr_(other.peer_addr_),
      open_(other.open_) {
    other.local_addr_ = NetAddress{};
    other.peer_addr_ = NetAddress{};
    other.open_ = false;
}

LoopbackTransport& LoopbackTransport::operator=(LoopbackTransport&& other) noexcept {
    if (this != &other) {
        close();
        hub_ = std::move(other.hub_);
        local_addr_ = other.local_addr_;
        peer_addr_ = other.peer_addr_;
        open_ = other.open_;
        other.local_addr_ = NetAddress{};
        other.peer_addr_ = NetAddress{};
        other.open_ = false;
    }
    return *this;
}

std::pair<std::unique_ptr<LoopbackTransport>, std::unique_ptr<LoopbackTransport>>
LoopbackTransport::create_pair(const LoopbackConfig& cfg_a_to_b, const LoopbackConfig& cfg_b_to_a) {
    auto hub = std::make_shared<LoopbackHub>();
    const NetAddress addr_a = NetAddress::loopback_v4(10001);
    const NetAddress addr_b = NetAddress::loopback_v4(10002);
    // Inbound config on B governs packets sent A -> B; inbound on A governs B -> A.
    auto a = hub->create_endpoint(addr_a, cfg_b_to_a);
    auto b = hub->create_endpoint(addr_b, cfg_a_to_b);
    a->set_peer_address(addr_b);
    b->set_peer_address(addr_a);
    return {std::move(a), std::move(b)};
}

Status LoopbackTransport::send(const NetAddress& dst, std::span<const uint8_t> data) {
    if (!is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "LoopbackTransport is closed"));
    }
    return hub_->enqueue_packet(local_addr_, dst, data);
}

Result<size_t> LoopbackTransport::recv(NetAddress& out_src, std::span<uint8_t> out_buf) {
    if (!is_open()) {
        return std::unexpected(make_error(ErrorCode::NetworkError, "LoopbackTransport is closed"));
    }
    return hub_->pop_packet(local_addr_, out_src, out_buf);
}

void LoopbackTransport::close() noexcept {
    if (hub_ && open_) {
        hub_->close_endpoint(local_addr_);
    }
    hub_.reset();
    local_addr_ = NetAddress{};
    peer_addr_ = NetAddress{};
    open_ = false;
}

void LoopbackTransport::advance_time(double dt_sec) noexcept {
    if (hub_) {
        hub_->advance_time(dt_sec);
    }
}

void LoopbackTransport::set_time(double now_sec) noexcept {
    if (hub_) {
        hub_->set_time(now_sec);
    }
}

void LoopbackTransport::set_config(const LoopbackConfig& cfg) {
    if (hub_ && open_) {
        hub_->set_config(local_addr_, cfg);
    }
}

} // namespace stratum::network
