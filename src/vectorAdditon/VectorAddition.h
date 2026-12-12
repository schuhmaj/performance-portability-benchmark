#pragma once

#include "benchmark/benchmark.h"
#include "common/UtilityFloatArithmetic.h"

#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <utility>
#include <exception>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <sys/stat.h>

namespace ppb {

    namespace VectorAdditionBenchmarkConf {
#if FLOAT_BITS == 32
        using float_type = float;
#elif FLOAT_BITS == 64
        using float_type = double;
#else
#error "Invliad float bits size"
#endif
#ifdef PPB_PROFILING
        // Profiling mode (see common/Profiling.h): a single input, the largest one.
        constexpr double MIN_SIZE = 1e8;
        constexpr double MAX_SIZE = 1e8;
#else
        constexpr double MIN_SIZE = 1e3;
        constexpr double MAX_SIZE = 1e8;
#endif

        inline void addContext(const char* paradigm) {
            benchmark::AddCustomContext("paradigm", paradigm);
            benchmark::AddCustomContext("float_type", util::to_string<float_type>());
        }
    }

    /**
     * Simple Class offering a vector addition benchmark
     */
    template<class Implementation>
    class VectorAddition {

        using FloatType = typename Implementation::float_type;

        /** The size of the vector addition */
        size_t _size;

        /** First input vector to be summed */
        std::vector<FloatType> _inA;

        /** Second input vector to be summed */
        std::vector<FloatType> _inB;

        Implementation _impl;

    public:
        /**
         * Constructs a new Vector Addition class with a given size.
         * Initializes the classes' input vectors with incrementing numbers, a from zero and b from one, so a + b
         * differs from a + a and from b + b, and
         * fully zeros the output vector.
         * @param size - the size of the vector addition
         */
        explicit VectorAddition(const size_t size) : _size{size}, _inA(size), _inB(size) {
            std::iota(_inA.begin(), _inA.end(), 0);
            std::iota(_inB.begin(), _inB.end(), 1);
        }

        /** Default Destructor */
        ~VectorAddition() = default;

        /**
         * Performs the vector addition and returns the _outC vector.
         * @return results of inA + inB
         */
        std::pair<std::vector<FloatType>, double> operator()() {
            return _impl(_inA, _inB);
        }

        /**
         * Static method for benchmarking the vector addition, i.e. the operator() of the VectorAddition class
         * The time measurements are conducted using std::chrono::high_resolution_clock.
         * The complexity, i.e. the size N of the vectors, is inserted into the Google Benchmark state object along
         * the time measurements.
         * @param state the benchmarking state, must contain a range determining the size of the vectors to be added
         */
        static void inline benchmark(benchmark::State& state) {
            const size_t size = state.range(0);
            VectorAddition vec{size};

#ifndef PPB_MEASURE_ONLY_KERNEL
            double kernelTime = 0;
#endif
            for (auto _ : state) {
                auto [result, time] = vec();
                benchmark::DoNotOptimize(result);
                // Only used with UseManualTime(); SetIterationTime takes seconds, time is in nanoseconds
                state.SetIterationTime(time * 1e-9);
#ifndef PPB_MEASURE_ONLY_KERNEL
                kernelTime += time;
#endif

                // Sanity Check that the Vector Addition was actually successful (this is not in the benchmark by design)
                if (result[1] != vec._inA[1] + vec._inB[1]) {
                    std::stringstream ss{};
                    ss << "Vector addition failed! " << result[1] << " != " << vec._inA[1] << " + " << vec._inB[1];
                    throw std::runtime_error(ss.str());
                }
            }
#ifndef PPB_PROFILING
            // One more untimed call, checked in full; profiling mode leaves it out so a profiler sees one launch per size
            const std::vector<FloatType> result = vec().first;
            if (result.size() != size) {
                std::stringstream ss{};
                ss << "Vector addition returned " << result.size() << " elements instead of " << size;
                throw std::runtime_error(ss.str());
            }
            for (size_t i = 0; i < size; ++i) {
                if (result[i] != vec._inA[i] + vec._inB[i]) {
                    std::stringstream ss{};
                    ss << "Vector addition failed at index " << i << "! " << result[i] << " != " << vec._inA[i] << " + " << vec._inB[i];
                    throw std::runtime_error(ss.str());
                }
            }
#endif
#ifndef PPB_MEASURE_ONLY_KERNEL
            state.counters["kernel_time"] = benchmark::Counter(kernelTime, benchmark::Counter::kAvgIterations);
#endif
            state.SetComplexityN(static_cast<long long>(size));
        }

    };
} // namespace ppb
