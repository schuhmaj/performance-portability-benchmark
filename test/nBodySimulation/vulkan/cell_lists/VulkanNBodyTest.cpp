#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "NBodyTest.h"
#include "nBodySimulation/vulkan/cell_lists/Impl_Vulkan.h"

TEST_P(NBodyTest, ImplVulkan_Implementation) {
    const int size = GetParam();
    this->runTest<ppb::ImplVulkan<float>>(size, RELATIVE_EPSILON, CELL_LISTS_ABSOLUTE_EPSILON);
}

TEST_F(NBodyEnergyTest, ImplVulkan_EnergyConservation) {
    this->runEnergyConservationTest<ppb::ImplVulkan<float>>();
}

INSTANTIATE_TEST_SUITE_P(BySize, NBodyTest, ::testing::Values(10, 100));
