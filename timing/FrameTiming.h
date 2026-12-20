#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace frame_timing {
enum class Phase { Features, Propagation, Preprocessing, Correction, Excluded };
class Frame {
public:
    using Clock = std::chrono::steady_clock;
    explicit Frame(bool enabled) : enabled_(enabled) {}
    class Scope {
    public:
        Scope(Frame* frame, Phase phase)
            : frame_(frame), previous_(frame ? frame->phase_ : Phase::Excluded)
        {
            if (frame_) frame_->switchTo(phase);
        }
        ~Scope() { if (frame_) frame_->switchTo(previous_); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        void switchTo(Phase phase) { if (frame_) frame_->switchTo(phase); }
    private:
        Frame* frame_;
        Phase previous_;
    };
    const std::array<double, 4>& milliseconds() const { return milliseconds_; }
    void reset()
    {
        phase_ = Phase::Excluded;
        milliseconds_.fill(0.0);
    }
private:
    void switchTo(Phase next)
    {
        if (!enabled_) return;
        const auto now = Clock::now();
        if (phase_ != Phase::Excluded) {
            milliseconds_[static_cast<std::size_t>(phase_)] +=
                std::chrono::duration<double, std::milli>(now - last_).count();
        }
        phase_ = next;
        last_ = now;
    }
    bool enabled_;
    Phase phase_ = Phase::Excluded;
    Clock::time_point last_{};
    std::array<double, 4> milliseconds_{};
};
struct Row {
    double image_time = 0.0;
    std::array<double, 4> milliseconds{};
    double total() const
    {
        return milliseconds[0] + milliseconds[1] +
               milliseconds[2] + milliseconds[3];
    }
};
inline void write(const std::string& path, const std::vector<Row>& rows)
{
    std::ofstream csv(path);
    if (!csv) throw std::runtime_error("Cannot write frame timing CSV: " + path);
    csv << std::setprecision(17)
        << "frame,image_timestamp,features_ms,propagation_ms,preprocessing_ms,correction_ms,total_ms,included_in_statistics\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        csv << i << ',' << rows[i].image_time;
        for (double value : rows[i].milliseconds) csv << ',' << value;
        csv << ',' << rows[i].total() << ',' << (i >= 10) << '\n';
    }
    const std::size_t excluded = std::min<std::size_t>(10, rows.size());
    const std::size_t included = rows.size() - excluded;
    std::array<double, 4> means{};
    if (included > 0) {
        for (std::size_t i = excluded; i < rows.size(); ++i) {
            for (std::size_t j = 0; j < means.size(); ++j) {
                means[j] += rows[i].milliseconds[j];
            }
        }
        for (double& mean : means) mean /= static_cast<double>(included);
    }
    const double mean_total = included > 0
        ? means[0] + means[1] + means[2] + means[3]
        : NAN;
    std::ofstream summary(path + ".summary.json");
    if (!summary) throw std::runtime_error("Cannot write frame timing summary");
    summary << std::setprecision(17)
        << "{\n  \"recorded_frames\": " << rows.size()
        << ",\n  \"excluded_first_frames\": " << excluded
        << ",\n  \"included_frames\": " << included;
    const auto number = [&](const char* name, double value) {
        summary << ",\n  \"" << name << "\": ";
        if (std::isfinite(value)) summary << value;
        else summary << "null";
    };
    const char* names[] = {
        "mean_features_ms", "mean_propagation_ms",
        "mean_preprocessing_ms", "mean_correction_ms"};
    for (std::size_t i = 0; i < means.size(); ++i) {
        number(names[i], included > 0 ? means[i] : NAN);
    }
    number("mean_total_ms", mean_total);
    summary << "\n}\n";
    std::cout << "[Timing] recorded=" << rows.size()
              << " included=" << included
              << " mean_ms=" << mean_total << '\n';
}
}
