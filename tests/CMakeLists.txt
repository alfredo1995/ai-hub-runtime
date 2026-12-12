# Tests

add_executable(test_runtime test_runtime.cpp)
target_link_libraries(test_runtime ai-hub-runtime)
add_test(NAME test_runtime COMMAND test_runtime)

add_executable(test_model_loading test_model_loading.cpp)
target_link_libraries(test_model_loading ai-hub-runtime)
add_test(NAME test_model_loading COMMAND test_model_loading)

add_executable(test_inference test_inference.cpp)
target_link_libraries(test_inference ai-hub-runtime)
add_test(NAME test_inference COMMAND test_inference)

add_executable(test_memory test_memory.cpp)
target_link_libraries(test_memory ai-hub-runtime)
add_test(NAME test_memory COMMAND test_memory)

# Test discovery
set_tests_properties(test_runtime test_model_loading test_inference test_memory
    PROPERTIES TIMEOUT 60
)