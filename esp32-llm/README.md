# Running a LLM on the ESP32

This project builds on top of this github repo: https://github.com/DaveBben/esp32-llm.git

It loads a small language model onto an ESP32 and uses it to generate a lightshow pattern based on a text prompt sent over UART.

## Implementation Details
The model is a small transformer-based language model trained on text sequences representing lightshow patterns. The training data consists of sequences of special tokens representing light patterns, separated by `<SEP>` tokens, and ending with an `<EOT>` token. The model is trained to predict the next token in the sequence given the previous tokens.

The ESP32 code loads the trained model and tokenizer, receives text prompts over UART, encodes them into tokens, and generates continuations using the model. The generated tokens are then decoded back into light pattern commands, which are sent to the LED hardware to create the lightshow.
