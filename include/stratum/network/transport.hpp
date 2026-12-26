#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/rng.hpp"
#include "stratum/network/protocol.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace stratum::network {

enum class AddressFamily : uint8_t {
    IPv4 = 0,
    IPv6 = 1
};

struct NetAddress {
    AddressFamily family = AddressFamily::IPv4;
    std::array<uint8_t, 16> bytes{};
    uint16_t port = 0;

    [[nodiscard]] static NetAddress loopback_v4(uint16_t port = 0) noexcept;
    [[nodiscard]] static NetAddress any_v4(uint16_t port = 0) noexcept;
    [[nodiscard]] static NetAddress loopback_v6(uint16_t port = 0) noexcept;
    [[nodiscard]] static NetAddress any_v6(uint16_t port = 0) noexcept;
    [[nodiscard]] static Result<NetAddress> parse(std::string_view host, uint16_t port);

    [[nodiscard]] std::string to_string() const;
    [[nodiscard]] bool operator==(const NetAddress& other) const noexcept = default;
};

struct NetAddressHash {
    [[nodiscard]] size_t operator()(const NetAddress& a) const noexcept;
};

class ITransport {
public:
    virtual ~ITransport() = default;

    [[nodiscard]] virtual Status send(const NetAddress& dst, std::span<const uint8_t> data) = 0;
    [[nodiscard]] virtual Result<size_t> recv(NetAddress& out_src, std::span<uint8_t> out_buf) = 0;
    [[nodiscard]] virtual uint16_t local_port() const noexcept = 0;
    [[nodiscard]] virtual NetAddress local_address() const noexcept = 0;
    virtual void close() noexcept = 0;
    [[nodiscard]] virtual bool is_open() const noexcept = 0;
};

class UdpTransport final : public ITransport {
public:
    UdpTransport() noexcept = default;
    ~UdpTransport() override;

    UdpTransport(const UdpTransport&) = delete;
    UdpTransport& operator=(const UdpTransport&) = delete;
    UdpTransport(UdpTransport&& other) noexcept;
    UdpTransport& operator=(UdpTransport&& other) noexcept;

    [[nodiscard]] Status bind(const NetAddress& addr);
    [[nodiscard]] Status open(AddressFamily family = AddressFamily::IPv4);

    [[nodiscard]] Status send(const NetAddress& dst, std::span<const uint8_t> data) override;
    [[nodiscard]] Result<size_t> recv(NetAddress& out_src, std::span<uint8_t> out_buf) override;
    [[nodiscard]] uint16_t local_port() const noexcept override { return local_addr_.port; }
    [[nodiscard]] NetAddress local_address() const noexcept override { return local_addr_; }
    void close() noexcept override;
    [[nodiscard]] bool is_open() const noexcept override { return socket_fd_ != -1; }

private:
    [[nodiscard]] Status refresh_local_address() noexcept;

    intptr_t socket_fd_ = -1;
    bool platform_init_held_ = false;
    NetAddress local_addr_{};
};

struct LoopbackConfig {
    double base_latency_sec = 0.0;
    double jitter_sec = 0.0;
    float drop_rate = 0.0f;
    uint64_t seed = 0x517cc1b727220a95ULL;
};

class LoopbackTransport;

class LoopbackHub : public std::enable_shared_from_this<LoopbackHub> {
public:
    LoopbackHub() = default;
    ~LoopbackHub();

    [[nodiscard]] std::unique_ptr<LoopbackTransport> create_endpoint(
        const NetAddress& addr,
        const LoopbackConfig& cfg = {});

    void advance_time(double dt_sec) noexcept;
    void set_time(double now_sec) noexcept;
    [[nodiscard]] double now_sec() const noexcept;
    void set_config(const NetAddress& addr, const LoopbackConfig& cfg);

private:
    friend class LoopbackTransport;

    struct QueuedPacket {
        NetAddress src{};
        double deliver_time_sec = 0.0;
        uint64_t order_id = 0;
        NetworkVector<uint8_t> data;
    };

    struct EndpointState {
        LoopbackConfig config{};
        Xoroshiro128Plus rng{};
        NetworkVector<QueuedPacket> inbox;
        uint64_t packets_sent = 0;
        uint64_t packets_dropped = 0;
        bool open = true;
    };

    Status enqueue_packet(const NetAddress& src,
                          const NetAddress& dst,
                          std::span<const uint8_t> data);
    Result<size_t> pop_packet(const NetAddress& dst,
                              NetAddress& out_src,
                              std::span<uint8_t> out_buf);
    void close_endpoint(const NetAddress& addr) noexcept;

    using EndpointMap = std::unordered_map<
        NetAddress,
        EndpointState,
        NetAddressHash,
        std::equal_to<NetAddress>,
        NetworkAllocator<std::pair<const NetAddress, EndpointState>>>;

    mutable std::mutex mutex_;
    EndpointMap endpoints_;
    double now_sec_ = 0.0;
    uint64_t next_order_id_ = 1;
};

class LoopbackTransport final : public ITransport {
public:
    ~LoopbackTransport() override;

    LoopbackTransport(const LoopbackTransport&) = delete;
    LoopbackTransport& operator=(const LoopbackTransport&) = delete;
    LoopbackTransport(LoopbackTransport&& other) noexcept;
    LoopbackTransport& operator=(LoopbackTransport&& other) noexcept;

    [[nodiscard]] static std::pair<std::unique_ptr<LoopbackTransport>,
                                   std::unique_ptr<LoopbackTransport>>
    create_pair(const LoopbackConfig& cfg_a_to_b = {}, const LoopbackConfig& cfg_b_to_a = {});

    [[nodiscard]] Status send(const NetAddress& dst, std::span<const uint8_t> data) override;
    [[nodiscard]] Result<size_t> recv(NetAddress& out_src, std::span<uint8_t> out_buf) override;
    [[nodiscard]] uint16_t local_port() const noexcept override { return local_addr_.port; }
    [[nodiscard]] NetAddress local_address() const noexcept override { return local_addr_; }
    void close() noexcept override;
    [[nodiscard]] bool is_open() const noexcept override { return open_ && hub_ != nullptr; }

    [[nodiscard]] const NetAddress& peer_address() const noexcept { return peer_addr_; }
    void set_peer_address(const NetAddress& peer) noexcept { peer_addr_ = peer; }

    void advance_time(double dt_sec) noexcept;
    void set_time(double now_sec) noexcept;
    void set_config(const LoopbackConfig& cfg);
    [[nodiscard]] std::shared_ptr<LoopbackHub> hub() const noexcept { return hub_; }

private:
    friend class LoopbackHub;

    LoopbackTransport(std::shared_ptr<LoopbackHub> hub, NetAddress local_addr) noexcept;

    std::shared_ptr<LoopbackHub> hub_;
    NetAddress local_addr_{};
    NetAddress peer_addr_{};
    bool open_ = false;
};

} // namespace stratum::network
