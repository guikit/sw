cmake_minimum_required(VERSION 3.21)
project(guikit_sw VERSION 1.0.0 LANGUAGES CXX)

if (PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

option(GUIKIT_SW_BUILD_TESTS "Build GuiKit Software Canvas unit tests" ${PROJECT_IS_TOP_LEVEL})
option(GUIKIT_SW_INSTALL "Enable CMake install targets for guikit_sw" ${PROJECT_IS_TOP_LEVEL})

if (GUIKIT_SW_BUILD_TESTS)
    enable_testing()
endif()

if (NOT TARGET guikit::core)
    if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/guikit/CMakeLists.txt")
        add_subdirectory(third_party/guikit EXCLUDE_FROM_ALL)
    elseif (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../guikit/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../guikit" "${CMAKE_CURRENT_BINARY_DIR}/guikit" EXCLUDE_FROM_ALL)
    else()
        find_package(guikit REQUIRED)
    endif()
endif()

set(GUIKIT_SW_HAS_TEXT OFF)
if (TARGET guikit::text)
    set(GUIKIT_SW_HAS_TEXT ON)
elseif (NOT KEEL_FREESTANDING AND NOT CMAKE_SYSTEM_NAME STREQUAL "Generic")
    find_package(guikit_text QUIET)
    if (TARGET guikit::text)
        set(GUIKIT_SW_HAS_TEXT ON)
    endif()
endif()

add_library(guikit_sw STATIC
    src/guikit/sw/sw_canvas.cpp
    src/guikit/sw/sw_path.cpp
    src/guikit/sw/sw_sdf.cpp
)
add_library(guikit::sw ALIAS guikit_sw)
set_target_properties(guikit_sw PROPERTIES EXPORT_NAME sw)

target_compile_features(guikit_sw PUBLIC cxx_std_20)
target_include_directories(guikit_sw
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(guikit_sw PUBLIC guikit::core)
if (GUIKIT_SW_HAS_TEXT AND TARGET guikit::text)
    target_link_libraries(guikit_sw PUBLIC guikit::text)
    target_compile_definitions(guikit_sw PRIVATE GUIKIT_SW_HAS_TEXT_ENGINE=1)
endif()

set(_SW_STANDALONE_HEADERS ${GUIKIT_SW_BUILD_TESTS})
if (KEEL_FREESTANDING OR CMAKE_SYSTEM_NAME STREQUAL "Generic")
    set(_SW_STANDALONE_HEADERS OFF)
endif()

if (COMMAND keel_enforce_guidelines)
    keel_enforce_guidelines(guikit_sw
        HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
        STANDALONE_HEADERS ${_SW_STANDALONE_HEADERS}
        TEST_NAME guikit_sw_header_purity_scan
    )
endif()

if (GUIKIT_SW_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    install(TARGETS guikit_sw
        EXPORT guikitSwTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/guikit"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    install(EXPORT guikitSwTargets
        FILE guikitSwTargets.cmake
        NAMESPACE guikit::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/guikit_sw"
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/guikit_swConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/guikit_swConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/guikit_sw"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/guikit_swConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/guikit_swConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/guikit_swConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/guikit_sw"
    )
endif()

if (GUIKIT_SW_BUILD_TESTS AND NOT KEEL_FREESTANDING AND NOT CMAKE_SYSTEM_NAME STREQUAL "Generic")
    add_executable(test_sw tests/test_sw.cpp)
    target_link_libraries(test_sw PRIVATE guikit::sw)
    if (COMMAND guikit_enforce_guidelines)
        guikit_enforce_guidelines(test_sw)
    endif()
    add_test(NAME sw COMMAND test_sw)
endif()
