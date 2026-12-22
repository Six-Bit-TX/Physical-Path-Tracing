#pragma once
#include "dynamics.h"
#include <memory>

namespace ppt {
// Both schedulers use the same tick-start dynamics and immutable anchor inventory.
// query() returns a sorted unique list, valid until the next query/destruction.
// Dynamics::step filters already released anchors, including origin bins of debris.
class Candidates {
public:
    Candidates(const char* path, bool full);
    ~Candidates();
    Candidates(const Candidates&) = delete;
    Candidates& operator=(const Candidates&) = delete;
    const std::vector<Cell>& query(const Dynamics& sim);
    std::uint64_t visited=0, ticks=0, particles=0, gpuBytes=0, returned=0;
private:
    struct Impl;
    std::unique_ptr<Impl> state;
};
}
