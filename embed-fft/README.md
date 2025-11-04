# Embedded FFT for Lightshow Patterns

This project implements an embedded Fast Fourier Transform (FFT) on an ESP32 microcontroller to generate lightshow patterns based on audio input. The system captures audio signals, processes them using FFT to extract frequency components, and then maps these components to LED light patterns.

## Implementation Details
The ESP32 receives audio input from SD card files, processes the audio data in real-time using an FFT algorithm, and generates corresponding light patterns. The FFT is implemented using fixed-point arithmetic to optimize performance on the ESP32's limited computational resources.