#pragma once

#include "stratum/core/error.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/network/prediction.hpp"
#include "stratum/network/replication.hpp"
#include "stratum/network/transport.hpp"

#include <cstdint>
#include <memory>

namespace stratum::physics {
class PhysicsWorld;
}

namespace stratum::network {

enum class NetworkRole : uint8_t {
    None = 0,
    Server = 1,
    Client = 2
};

struct NetworkConfig {
    NetworkRole role = NetworkRole::None;
    float tick_rate_hz = 20.0f;
    float idle_timeout_sec = 5.0f;
    double rtt_resend_sec = 0.05;
    double jitter_buffer_sec = 0.05;
    float default_view_radius = 100.0f;
    size_t mtu_bytes = kMaxPacketPayload;
};

class NetworkSystem {
public:
    NetworkSystem() = default;
    ~NetworkSystem();

    NetworkSystem(const NetworkSystem&) = delete;
    NetworkSystem& operator=(const NetworkSystem&) = delete;
    NetworkSystem(NetworkSystem&&) noexcept = default;
    NetworkSystem& operator=(NetworkSystem&&) noexcept = default;

    [[nodiscard]] Status init_server(std::unique_ptr<ITransport> transport,
                                     const NetworkConfig& cfg = {});

    [[nodiscard]] Status init_client(std::unique_ptr<ITransport> transport,
                                     const NetAddress& server_addr,
                                     const NetworkConfig& cfg = {});

    void shutdown() noexcept;

    void update(ecs::World& world, float dt);
    void update(ecs::World& world, physics::PhysicsWorld* physics, float dt);

    void set_predicted_entity(ecs::Entity entity,
                              uint32_t net_id,
                              PredictionController::StepFn step_fn = {});

    [[nodiscard]] Status submit_local_input(ClientInputCmd& cmd, ecs::World& world);

    [[nodiscard]] NetworkRole role() const noexcept { return config_.role; }
    [[nodiscard]] const NetworkConfig& config() const noexcept { return config_; }
    [[nodiscard]] bool is_active() const noexcept { return config_.role != NetworkRole::None && transport_ != nullptr; }
    [[nodiscard]] bool is_connected() const noexcept;
    [[nodiscard]] uint32_t client_id() const noexcept;
    [[nodiscard]] double now_sec() const noexcept { return now_sec_; }

    [[nodiscard]] ITransport* transport() noexcept { return transport_.get(); }
    [[nodiscard]] const ITransport* transport() const noexcept { return transport_.get(); }
    [[nodiscard]] ReplicationServer* server() noexcept { return server_.get(); }
    [[nodiscard]] const ReplicationServer* server() const noexcept { return server_.get(); }
    [[nodiscard]] ReplicationClient* client() noexcept { return client_.get(); }
    [[nodiscard]] const ReplicationClient* client() const noexcept { return client_.get(); }
    [[nodiscard]] PredictionController& prediction() noexcept { return prediction_; }
    [[nodiscard]] const PredictionController& prediction() const noexcept { return prediction_; }

private:
    NetworkConfig config_{};
    std::unique_ptr<ITransport> transport_;
    std::unique_ptr<ReplicationServer> server_;
    std::unique_ptr<ReplicationClient> client_;
    PredictionController prediction_;

    ecs::Entity predicted_entity_ = ecs::Entity::null();
    uint32_t predicted_net_id_ = 0;
    PredictionController::StepFn prediction_step_fn_{};
    uint16_t next_input_seq_ = 1;
    uint32_t last_reconciled_server_tick_ = 0;

    double now_sec_ = 0.0;
    double snapshot_accum_ = 0.0;
};

} // namespace stratum::network
