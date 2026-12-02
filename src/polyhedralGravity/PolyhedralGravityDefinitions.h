#pragma once

#if defined(__HIPCC__) || defined(__HIP__)
#define FUNC_PREFIX __device__ __host__
#define CTOR_PREFIX __device__ __host__
#elif defined(__clang__) && defined(__CUDA__)
#define FUNC_PREFIX __device__ __host__
#define CTOR_PREFIX __device__ __host__
#elif defined(__CUDACC__)
#define FUNC_PREFIX __device__ __host__
#define CTOR_PREFIX __device__ __host__
#elif defined(_OPENACC)
#define FUNC_PREFIX _Pragma("acc routine")
#define CTOR_PREFIX
#else
#define FUNC_PREFIX
#define CTOR_PREFIX
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <fstream>
#include <sstream>

#include "tetgen.h"

constexpr double EPSILON_ZERO_OFFSET = 1e-14;
constexpr double EPSILON_ALMOST_EQUAL = 1e-10;

/**
 * The gravitational constant G in [m^3/(kg*s^2)].
 * @related in his paper above Equation (4)C
 */
constexpr double GRAVITATIONAL_CONSTANT = 6.67430e-11;

#if FLOAT_BITS == 32
using FloatType = float;
#elif FLOAT_BITS == 64
using FloatType = double;
#elif FLOAT_BITS == 128
using FloatType = __float128;
#else
#error "Invliad float bits size"
#endif

// The constants are given in the precision of the evaluation, so that they do not drag
// double precision arithmetic into a single precision kernel.
constexpr FloatType PI =
        3.1415926535897932384626433832795028841971693993751058209749445923;
constexpr FloatType PI2 =
        6.2831853071795864769252867665590057683943387987502116419498891846;
constexpr FloatType PI_2 =
        1.5707963267948966192313216916397514420985846996875529104874722961;

/**
 * The radius around zero which is treated as zero, in the precision of the evaluation.
 *
 * EPSILON_ZERO_OFFSET is scaled by how much coarser FloatType resolves than double, i.e. it
 * stays at 1e-14 in double precision and becomes ~5.4e-6 in single precision. The singular
 * positions of the computation point are detected by comparing distances against this radius,
 * and a radius below the precision's own resolution misses them.
 */
#if FLOAT_BITS == 128
constexpr FloatType EPSILON_ZERO = EPSILON_ZERO_OFFSET;
#else
constexpr FloatType EPSILON_ZERO = static_cast<FloatType>(
        EPSILON_ZERO_OFFSET * (std::numeric_limits<FloatType>::epsilon() / std::numeric_limits<double>::epsilon()));
#endif


FUNC_PREFIX
inline bool almostEqualRelative(FloatType lhs, FloatType rhs,
                                double epsilon = EPSILON_ALMOST_EQUAL) {
    const FloatType diff = std::abs(rhs - lhs);
    const FloatType largerValue = std::max(std::abs(rhs), std::abs(lhs));
    return diff <= largerValue * epsilon;
}

template<typename T = FloatType>
struct Array3Base {
    T data[3];

    constexpr Array3Base()
        : data{{}, {}, {}} {
    }
    constexpr Array3Base(const T x, const T y, const T z)
        : data{x, y, z} {
    }

    FUNC_PREFIX Array3Base<T> operator+(const Array3Base<T> &rhs) const {
        return {data[0] + rhs.data[0], data[1] + rhs.data[1], data[2] + rhs.data[2]};
    }
    FUNC_PREFIX Array3Base<T> operator-(const Array3Base<T> &rhs) const {
        return {data[0] - rhs.data[0], data[1] - rhs.data[1], data[2] - rhs.data[2]};
    }
    FUNC_PREFIX Array3Base<T> operator*(const Array3Base<T> &rhs) const {
        return {data[0] * rhs.data[0], data[1] * rhs.data[1], data[2] * rhs.data[2]};
    }
    FUNC_PREFIX Array3Base<T> operator/(T scalar) const {
        return {data[0] / scalar, data[1] / scalar, data[2] / scalar};
    }
    FUNC_PREFIX Array3Base<T> operator*(T scalar) const {
        return {data[0] * scalar, data[1] * scalar, data[2] * scalar};
    }
    FUNC_PREFIX T &operator[](const size_t index) {
        return data[index];
    }
    FUNC_PREFIX T operator[](const size_t index) const {
        return data[index];
    }
};

template<typename T = FloatType>
struct Array6Base {
    T data[6];
    constexpr Array6Base()
        : data{} {
    }
    constexpr Array6Base(const T v1, const T v2, const T v3, const T v4, const T v5, const T v6)
        : data{v1, v2, v3, v4, v5, v6} {
    }
    FUNC_PREFIX Array6Base operator+(const Array6Base &rhs) const {
        return {data[0] + rhs.data[0], data[1] + rhs.data[1], data[2] + rhs.data[2], data[3] + rhs.data[3], data[4] + rhs.data[4], data[5] + rhs.data[5]};
    }
    FUNC_PREFIX Array6Base operator*(const T scalar) const {
        return {data[0] * scalar, data[1] * scalar, data[2] * scalar,
                data[3] * scalar, data[4] * scalar, data[5] * scalar};
    }
    FUNC_PREFIX T operator[](const size_t index) const {
        return data[index];
    }
};

using Array3 = Array3Base<FloatType>;
using Array6 = Array6Base<FloatType>;
using IndexArray3 = Array3Base<size_t>;
using Array3Triplet = Array3Base<Array3Base<FloatType>>;

// GravityModelResult and Singularity are aggregates on purpose: a user-provided
// constructor makes nvc++ (-stdpar=gpu, NVHPC 26.3) emit a `__staticinit` constant
// with malformed NVVM IR (`float 0` instead of `float 0.0`), aborting device compilation.
struct GravityModelResult {
    FloatType potential;
    Array3 acceleration;
    Array6 gradiometricTensor;

    FUNC_PREFIX GravityModelResult &operator+=(const GravityModelResult &rhs) {
        potential += rhs.potential;
        acceleration = acceleration + rhs.acceleration;
        gradiometricTensor = gradiometricTensor + rhs.gradiometricTensor;

        return *this;
    }

    FUNC_PREFIX GravityModelResult operator+(const GravityModelResult &rhs) const {
        return {potential + rhs.potential, acceleration + rhs.acceleration, gradiometricTensor + rhs.gradiometricTensor};
    }
};

struct Singularity {
    FloatType a;
    Array3 b;
};

struct Distance {
    FloatType l1;
    FloatType l2;
    FloatType s1;
    FloatType s2;
};

struct TranscendentalExpression {
    FloatType ln;
    FloatType an;
};

#if FLOAT_BITS == 128
FUNC_PREFIX inline FloatType euclideanNorm(const Array3 &a) {
    return __builtin_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}
#else
FUNC_PREFIX inline FloatType euclideanNorm(const Array3 &a) {
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}
#endif

FUNC_PREFIX inline Array3 cross(const Array3 &lhs,
                                const Array3 &rhs) {
    Array3 result{};
    result[0] = lhs[1] * rhs[2] - lhs[2] * rhs[1];
    result[1] = lhs[2] * rhs[0] - lhs[0] * rhs[2];
    result[2] = lhs[0] * rhs[1] - lhs[1] * rhs[0];
    return result;
}

FUNC_PREFIX inline Array3 normal(const Array3 &first,
                                 const Array3 &second) {
    const Array3 crossProduct = cross(first, second);
    const auto norm = euclideanNorm(crossProduct);
    return crossProduct / norm;
}

FUNC_PREFIX inline FloatType dot(const Array3 &lhs, const Array3 &rhs) {
    return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
}

FUNC_PREFIX
inline FloatType sgn(FloatType val, FloatType cutoffEpsilon = EPSILON_ZERO) {
    return val < -cutoffEpsilon ? FloatType{-1} : val > cutoffEpsilon ? FloatType{1}
                                                                        : FloatType{0};
}

/**
 * Calculates the magnitude between two values and return true if the magnitude
 * between the exponents in greater than 17.
 * @tparam T numerical type
 * @param first first number
 * @param second second number
 * @return true if the difference is too be huge, so that floating point
 * absorption will happen
 */
FUNC_PREFIX inline bool isCriticalDifference(const FloatType &first, const FloatType &second) {
    // 50 is the (log2) exponent of the floating point (1 / 1e-15)
    constexpr int maxExponentDifference = 50;
    int x, y;

#if FLOAT_BITS == 128
    __builtin_frexpf(first, &x);
    __builtin_frexpf(second, &y);
#else
    std::frexp(first, &x);
    std::frexp(second, &y);
#endif
    return std::abs(x - y) > maxExponentDifference;
}

FUNC_PREFIX inline Array6 concat(const Array3 &first, const Array3 &second) {
    return {first[0], first[1], first[2], second[0], second[1], second[2]};
}

struct GlobalResources {
    GlobalResources(int &argc, char *argv[]);
    ~GlobalResources();
};

inline void read_tetgen(const std::string &filename_base, std::vector<Array3> &Vertices, std::vector<IndexArray3> &Faces) {
    tetgenio reader{};

    reader.load_node(const_cast<char *>(filename_base.c_str()));
    Vertices.clear();
    Vertices.reserve(reader.numberofpoints);
    for (size_t i = 0; i < reader.numberofpoints * 3; i += 3) {
        Vertices.emplace_back(
                reader.pointlist[i],
                reader.pointlist[i + 1],
                reader.pointlist[i + 2]);
    }

    reader.load_face(const_cast<char *>(filename_base.c_str()));
    Faces.clear();
    Faces.reserve(reader.numberoftrifaces);
    for (size_t i = 0; i < reader.numberoftrifaces * 3; i += 3) {
        Faces.push_back({static_cast<size_t>(reader.trifacelist[i]),
                         static_cast<size_t>(reader.trifacelist[i + 1]),
                         static_cast<size_t>(reader.trifacelist[i + 2])});
    }
}

inline std::string trim_leading_whitespace(const std::string &line) {
    size_t start = line.find_first_not_of(" \t\r");
    if (start == std::string::npos) return "";
    return line.substr(start);
}

inline void read_obj(const std::string &filename, std::vector<Array3> &Vertices, std::vector<IndexArray3> &Faces) {
    Vertices.clear();
    Faces.clear();

    std::ifstream file(filename);

    if (!file) {
        throw std::runtime_error("Could not open " + filename + ", run data/download_models.sh first");
    }

    std::string line;

    int counter = 0;

    while (std::getline(file, line)) {
        counter++;
        line = trim_leading_whitespace(line);

        if (line.empty()) {
            continue;
        }

        if (line.front() == '#') {
            continue;
        }

        std::istringstream ss(line);
        std::string prefix;

        ss >> prefix;

        if (prefix == "v") {
            double x, y, z;
            ss >> x >> y >> z;
            Vertices.emplace_back(x, y, z);
        } else if (prefix == "f") {
            IndexArray3 faceIndices;
            for (int i = 0; i < 3; ++i) {
                std::string vertex;
                ss >> vertex;
                std::replace(vertex.begin(), vertex.end(), '/', ' ');
                std::istringstream vertexStream(vertex);
                size_t vertexIndex;
                vertexStream >> vertexIndex;
                faceIndices[i] = vertexIndex - 1;
            }
            Faces.push_back(faceIndices);
        } else if (prefix == "vn" || prefix == "o") {
            // Ignore
        } else {
            std::cerr << "Unknown prefix: " << prefix << " " << line.length() << " " << counter << std::endl;
        }
    }

    file.close();
}

class GravityEvaluableBase {
public:
    GravityEvaluableBase(const std::vector<Array3> &Vertices, const std::vector<IndexArray3> &Faces, const double density)
        : _density{density}, _vertices{Vertices}, _faces{Faces}, _initialized{false} {
    }
    // The body is written out instead of using '= default' on purpose: hipcc/ clang infer
    // '__host__ __device__' for defaulted special member functions, so a defaulted virtual destructor
    // is emitted for the device as well (it is referenced by the vtable) and drags whatever the
    // derived destructors touch - e.g. the host-only camp resource of the RAJA backend - into the
    // device image, where it fails to link. A user-provided destructor is plain '__host__'.
    virtual ~GravityEvaluableBase() {}
    virtual GravityModelResult evaluate(const Array3 &Point) {
        return {};
    };

    void set_density(const double density) {
        _density = density;
    }

protected:
    double _density;

    const std::vector<Array3> &_vertices;
    const std::vector<IndexArray3> &_faces;

    bool _initialized;
};

std::unique_ptr<GravityEvaluableBase> create_gravity_evaluable(
        const std::vector<Array3> &Vertices,
        const std::vector<IndexArray3> &Faces,
        double density);

using GravityEvaluablePtr = std::unique_ptr<GravityEvaluableBase>;
