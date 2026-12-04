cmake_minimum_required(VERSION 3.21)
project(hmrfbt_driver LANGUAGES CXX)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "SteamVR driver_hmrfbt must be built for 64-bit Windows")
endif()

add_library(driver_hmrfbt SHARED driver.cpp)
target_compile_features(driver_hmrfbt PRIVATE cxx_std_17)
target_include_directories(driver_hmrfbt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/openvr/headers)
target_compile_definitions(driver_hmrfbt PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
if(MSVC)
    target_compile_options(driver_hmrfbt PRIVATE /W4 /permissive- /EHsc)
    set_property(TARGET driver_hmrfbt PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    # Deliver straight into the driver folder the manifest and installer expect.
    set_target_properties(driver_hmrfbt PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/hmrfbt/bin/win64"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/hmrfbt/bin/win64")
endif()

add_executable(protocol_test tests/protocol_test.cpp)
target_compile_features(protocol_test PRIVATE cxx_std_17)
target_include_directories(protocol_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(MSVC)
    target_compile_options(protocol_test PRIVATE /W4 /permissive- /EHsc)
    set_property(TARGET protocol_test PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
enable_testing()
add_test(NAME protocol COMMAND protocol_test)
