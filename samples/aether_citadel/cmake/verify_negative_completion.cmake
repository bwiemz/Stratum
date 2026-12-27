# Rank 7 Negative Completion Gate Verification (cross-platform Linux/macOS/Windows MSVC)
# Proves that `--verify-completion` exits strictly non-zero (1) with exact unmet criterion
# diagnostics, valid JSON report (`"passed": false`), and `live_bytes=0` whenever required
# gameplay/engine milestones cannot be achieved.

if(NOT DEFINED AETHER_EXE OR NOT EXISTS "${AETHER_EXE}")
    message(FATAL_ERROR "AETHER_EXE does not exist: ${AETHER_EXE}")
endif()
if(NOT DEFINED AETHER_SRC_DIR OR NOT EXISTS "${AETHER_SRC_DIR}/scenes/level2_sanctum.stscene")
    message(FATAL_ERROR "AETHER_SRC_DIR invalid: ${AETHER_SRC_DIR}")
endif()
if(NOT DEFINED AETHER_WORK_DIR)
    message(FATAL_ERROR "AETHER_WORK_DIR must be defined")
endif()

file(REMOVE_RECURSE "${AETHER_WORK_DIR}")
file(MAKE_DIRECTORY "${AETHER_WORK_DIR}")

# Case 1: Insufficient simulation ticks (--sim-ticks 20) -> victory, relics, level transition unmet!
set(REPORT_SHORT "${AETHER_WORK_DIR}/short_run_report.json")
execute_process(
    COMMAND "${AETHER_EXE}"
        --headless
        --backend software
        --width 160
        --height 90
        --sim-ticks 20
        --verify-completion
        --json-report "${REPORT_SHORT}"
    WORKING_DIRECTORY "${AETHER_WORK_DIR}"
    RESULT_VARIABLE RC_SHORT
    OUTPUT_VARIABLE OUT_SHORT
    ERROR_VARIABLE ERR_SHORT
)

if(NOT RC_SHORT EQUAL 1)
    message(FATAL_ERROR
        "Expected exit code 1 for truncated --verify-completion run, got '${RC_SHORT}'.\n"
        "STDOUT:\n${OUT_SHORT}\nSTDERR:\n${ERR_SHORT}")
endif()
if(NOT OUT_SHORT MATCHES "live_bytes=0")
    message(FATAL_ERROR "Expected live_bytes=0 in truncated run stdout.\nSTDOUT:\n${OUT_SHORT}")
endif()
if(NOT ERR_SHORT MATCHES "\\[FAIL\\] victory")
    message(FATAL_ERROR "Expected '[FAIL] victory' in stderr.\nSTDERR:\n${ERR_SHORT}")
endif()
if(NOT ERR_SHORT MATCHES "\\[FAIL\\] relics_collected")
    message(FATAL_ERROR "Expected '[FAIL] relics_collected' in stderr.\nSTDERR:\n${ERR_SHORT}")
endif()
if(NOT ERR_SHORT MATCHES "\\[FAIL\\] level_transitions")
    message(FATAL_ERROR "Expected '[FAIL] level_transitions' in stderr.\nSTDERR:\n${ERR_SHORT}")
endif()
if(NOT EXISTS "${REPORT_SHORT}")
    message(FATAL_ERROR "Expected JSON report at ${REPORT_SHORT}")
endif()
file(READ "${REPORT_SHORT}" JSON_SHORT)
if(NOT JSON_SHORT MATCHES "\"passed\"[ \t]*:[ \t]*false" OR NOT JSON_SHORT MATCHES "\"live_bytes\"[ \t]*:[ \t]*0")
    message(FATAL_ERROR "Unexpected JSON report content for truncated run:\n${JSON_SHORT}")
endif()

# Case 2: Tampered Level 2 scene copy missing Relic_3 -> completes Level 1 & transition, reaches 2/3 relics, MUST fail!
file(MAKE_DIRECTORY "${AETHER_WORK_DIR}/tampered_game")
foreach(_dir IN ITEMS scenes prefabs materials animations ai sequences quests scripts assets)
    file(COPY "${AETHER_SRC_DIR}/${_dir}" DESTINATION "${AETHER_WORK_DIR}/tampered_game")
endforeach()
set(TAMPERED_L2 "${AETHER_WORK_DIR}/tampered_game/scenes/level2_sanctum.stscene")
file(READ "${TAMPERED_L2}" L2_TXT)
string(REGEX REPLACE "prefab_instance \"Relic_3\"[ \t\r\n]*\\{[^\\}]*\\}" "" L2_TAMPERED "${L2_TXT}")
if(L2_TAMPERED STREQUAL L2_TXT)
    message(FATAL_ERROR "Failed to remove Relic_3 from tampered Level 2 scene copy")
endif()
file(WRITE "${TAMPERED_L2}" "${L2_TAMPERED}")

set(REPORT_TAMPERED "${AETHER_WORK_DIR}/tampered_report.json")
execute_process(
    COMMAND "${AETHER_EXE}"
        --headless
        --backend software
        --width 160
        --height 90
        --sim-ticks 180
        --level2 "${TAMPERED_L2}"
        --verify-completion
        --json-report "${REPORT_TAMPERED}"
    WORKING_DIRECTORY "${AETHER_WORK_DIR}"
    RESULT_VARIABLE RC_TAMP
    OUTPUT_VARIABLE OUT_TAMP
    ERROR_VARIABLE ERR_TAMP
)

if(NOT RC_TAMP EQUAL 1)
    message(FATAL_ERROR
        "Expected exit code 1 for tampered Relic_3 --verify-completion run, got '${RC_TAMP}'.\n"
        "STDOUT:\n${OUT_TAMP}\nSTDERR:\n${ERR_TAMP}")
endif()
if(NOT OUT_TAMP MATCHES "relics=2/3")
    message(FATAL_ERROR "Expected relics=2/3 in tampered run stdout.\nSTDOUT:\n${OUT_TAMP}")
endif()
if(NOT OUT_TAMP MATCHES "live_bytes=0")
    message(FATAL_ERROR "Expected live_bytes=0 in tampered run stdout.\nSTDOUT:\n${OUT_TAMP}")
endif()
if(NOT ERR_TAMP MATCHES "\\[FAIL\\] victory" OR NOT ERR_TAMP MATCHES "\\[FAIL\\] relics_collected")
    message(FATAL_ERROR "Expected unmet victory & relics_collected diagnostics in tampered run stderr.\nSTDERR:\n${ERR_TAMP}")
endif()
if(NOT EXISTS "${REPORT_TAMPERED}")
    message(FATAL_ERROR "Expected JSON report at ${REPORT_TAMPERED}")
endif()
file(READ "${REPORT_TAMPERED}" JSON_TAMP)
if(NOT JSON_TAMP MATCHES "\"passed\"[ \t]*:[ \t]*false" OR NOT JSON_TAMP MATCHES "\"relics_collected\"[ \t]*:[ \t]*2")
    message(FATAL_ERROR "Unexpected JSON report content for tampered run:\n${JSON_TAMP}")
endif()

file(REMOVE_RECURSE "${AETHER_WORK_DIR}")
message(STATUS "Aether Citadel negative --verify-completion gate verified (2/2 failure modes caught, live_bytes=0)")
