cmake_minimum_required(VERSION 3.22)
project(ImproTune VERSION 1.0.0)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/JUCE/CMakeLists.txt")
  message(FATAL_ERROR "JUCE folder missing. Clone JUCE into ./JUCE")
endif()
add_subdirectory(JUCE)
juce_add_plugin(ImproTune
  COMPANY_NAME "Impro Prod"
  BUNDLE_ID "com.improprod.impotune"
  PLUGIN_MANUFACTURER_CODE ImPr PLUGIN_CODE ImTu
  FORMATS VST3 PRODUCT_NAME "Impro-Tune"
  IS_SYNTH FALSE NEEDS_MIDI_INPUT FALSE NEEDS_MIDI_OUTPUT FALSE IS_MIDI_EFFECT FALSE)
target_sources(ImproTune PRIVATE PluginProcessor.cpp)
target_compile_features(ImproTune PRIVATE cxx_std_17)
target_compile_definitions(ImproTune PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_DISPLAY_SPLASH_SCREEN=0)
target_link_libraries(ImproTune PRIVATE juce::juce_audio_utils juce::juce_dsp juce::juce_recommended_config_flags)
juce_generate_juce_header(ImproTune)
