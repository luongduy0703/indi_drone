/**
 * IndiDisturbance: gz-sim world system applying scheduled disturbance wrenches to a vehicle link, evaluated at
 * every physics step on the simulation time (PX4 SITL time = gz sim time, ULog timestamps match the events).
 *
 * Commands (gz.msgs.StringMsg on /indi_sim/disturbance), key=value separated by spaces:
 *   type=pulse|ramp|sine|clear   pulse: constant for duration; ramp: linear 0 -> 1 over ramp, held for hold;
 *                                sine: sin(2 pi freq t) for duration
 *   tx ty tz   torque [Nm] in the body FRD frame (PX4 convention: roll, pitch, yaw)
 *   fn fe fd   force [N] in the world NED frame (applied at the center of mass)
 *   duration ramp hold freq      [s] [s] [s] [Hz]
 *   id         label echoed in the events
 * Several disturbances may be active at the same time, they add up. type=clear removes all of them.
 *
 * Events (gz.msgs.StringMsg on /indi_sim/disturbance/events): "start id=<id> t_us=<sim time us> <command>" and
 * "end id=<id> t_us=<sim time us>".
 *
 * SDF parameters: <model_prefix> (default f450, first model whose name starts with it), <link_name> (base_link).
 */

#include <gz/msgs/stringmsg.pb.h>

#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Pose.hh>
#include <gz/transport/Node.hh>

#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace indi_sim
{

struct Disturbance {
	std::string type{"pulse"};
	std::string id;
	std::string command;
	gz::math::Vector3d torque_frd;
	gz::math::Vector3d force_ned;
	double duration{0.2};
	double ramp{0.0};
	double hold{0.0};
	double freq{0.0};
	double t_start{-1.0};  ///< [s] sim time, < 0: not started

	double length() const { return type == "ramp" ? ramp + hold : duration; }

	double profile(double t) const
	{
		if (t < 0.0 || t >= length()) {
			return 0.0;
		}

		if (type == "ramp") {
			return (ramp > 0.0 && t < ramp) ? t / ramp : 1.0;
		}

		if (type == "sine") {
			return std::sin(2.0 * M_PI * freq * t);
		}

		return 1.0;
	}
};

class IndiDisturbance : public gz::sim::System, public gz::sim::ISystemConfigure, public gz::sim::ISystemPreUpdate
{
public:
	void Configure(const gz::sim::Entity &, const std::shared_ptr<const sdf::Element> &sdf,
		       gz::sim::EntityComponentManager &, gz::sim::EventManager &) override
	{
		if (sdf->HasElement("model_prefix")) {
			_model_prefix = sdf->Get<std::string>("model_prefix");
		}

		if (sdf->HasElement("link_name")) {
			_link_name = sdf->Get<std::string>("link_name");
		}

		_node.Subscribe("/indi_sim/disturbance", &IndiDisturbance::onCommand, this);
		_events_pub = _node.Advertise<gz::msgs::StringMsg>("/indi_sim/disturbance/events");
	}

	void PreUpdate(const gz::sim::UpdateInfo &info, gz::sim::EntityComponentManager &ecm) override
	{
		if (info.paused) {
			return;
		}

		const double now = std::chrono::duration<double>(info.simTime).count();

		{
			std::lock_guard<std::mutex> lock(_mutex);

			for (auto &cmd : _pending) {
				if (cmd.type == "clear") {
					for (auto &d : _active) {
						publish("end id=" + d.id + " t_us=" + std::to_string(toUs(now)) + " cleared");
					}

					_active.clear();

				} else {
					cmd.t_start = now;
					publish("start id=" + cmd.id + " t_us=" + std::to_string(toUs(now)) + " " + cmd.command);
					_active.push_back(cmd);
				}
			}

			_pending.clear();
		}

		if (_active.empty()) {
			return;
		}

		if (_link == gz::sim::kNullEntity) {
			findLink(ecm);

			if (_link == gz::sim::kNullEntity) {
				return;
			}
		}

		gz::sim::Link link(_link);
		const auto pose = link.WorldPose(ecm);

		if (!pose) {
			return;
		}

		gz::math::Vector3d torque_frd, force_ned;

		for (auto it = _active.begin(); it != _active.end();) {
			const double t = now - it->t_start;

			if (t >= it->length()) {
				publish("end id=" + it->id + " t_us=" + std::to_string(toUs(now)));
				it = _active.erase(it);
				continue;
			}

			const double k = it->profile(t);
			torque_frd += k * it->torque_frd;
			force_ned += k * it->force_ned;
			++it;
		}

		// FRD body -> FLU body (gz link frame) -> world ENU; NED -> ENU
		const gz::math::Vector3d torque_flu(torque_frd.X(), -torque_frd.Y(), -torque_frd.Z());
		const gz::math::Vector3d torque_world = pose->Rot().RotateVector(torque_flu);
		const gz::math::Vector3d force_enu(force_ned.Y(), force_ned.X(), -force_ned.Z());
		link.AddWorldWrench(ecm, force_enu, torque_world);
	}

private:
	static long long toUs(double t) { return static_cast<long long>(std::llround(t * 1e6)); }

	void publish(const std::string &text)
	{
		gz::msgs::StringMsg msg;
		msg.set_data(text);
		_events_pub.Publish(msg);
	}

	void findLink(gz::sim::EntityComponentManager &ecm)
	{
		ecm.Each<gz::sim::components::Model, gz::sim::components::Name>(
			[&](const gz::sim::Entity &entity, const gz::sim::components::Model *,
		const gz::sim::components::Name *name) -> bool {
			if (name->Data().rfind(_model_prefix, 0) == 0) {
				gz::sim::Model model(entity);
				_link = model.LinkByName(ecm, _link_name);

				if (_link != gz::sim::kNullEntity) {
					gz::sim::enableComponent<gz::sim::components::WorldPose>(ecm, _link);
					return false;
				}
			}

			return true;
		});
	}

	void onCommand(const gz::msgs::StringMsg &msg)
	{
		Disturbance d;
		d.command = msg.data();
		std::istringstream stream(msg.data());
		std::string token;
		std::map<std::string, std::string> kv;

		while (stream >> token) {
			const auto eq = token.find('=');

			if (eq != std::string::npos) {
				kv[token.substr(0, eq)] = token.substr(eq + 1);
			}
		}

		auto num = [&](const char *key, double def) { return kv.count(key) ? std::stod(kv[key]) : def; };
		d.type = kv.count("type") ? kv["type"] : "pulse";
		d.id = kv.count("id") ? kv["id"] : std::to_string(_count);
		d.torque_frd.Set(num("tx", 0.0), num("ty", 0.0), num("tz", 0.0));
		d.force_ned.Set(num("fn", 0.0), num("fe", 0.0), num("fd", 0.0));
		d.duration = num("duration", 0.2);
		d.ramp = num("ramp", 0.0);
		d.hold = num("hold", 0.0);
		d.freq = num("freq", 0.0);
		_count++;

		std::lock_guard<std::mutex> lock(_mutex);
		_pending.push_back(d);
	}

	std::string _model_prefix{"f450"};
	std::string _link_name{"base_link"};
	gz::sim::Entity _link{gz::sim::kNullEntity};
	gz::transport::Node _node;
	gz::transport::Node::Publisher _events_pub;
	std::mutex _mutex;
	std::vector<Disturbance> _pending;
	std::vector<Disturbance> _active;
	int _count{0};
};

} // namespace indi_sim

GZ_ADD_PLUGIN(indi_sim::IndiDisturbance, gz::sim::System, gz::sim::ISystemConfigure, gz::sim::ISystemPreUpdate)
