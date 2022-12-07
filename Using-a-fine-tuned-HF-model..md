## Introduction
As you can see from the Open AI Github, till now (29/11/2022) they have not provided code to do custom fine-tuning of their model.

But, HuggingFace has integrated Whisper in their Transformers library and therefore it is possible to fine-tune Whisper, as described in the blog post [fine-tuning Whisper](https://huggingface.co/blog/fine-tune-whisper).

What is a little bit more difficult is to load a fine-tuned model in Whisper codebase.

The problem, basically, is in the fact that the Whisper model and the HF model use slightly different names for the layers.
In addition, if you use for fine-tuning a multi-GPU machine and use DDP it add "model." to the name of the layers.

Starting from a set of suggestion that you find [here](https://github.com/openai/whisper/discussions/64), I have developed the utility [match_layers](https://github.com/luigisaetta/whisper-app/blob/main/match_layers.py).

This utility works under these conditions:
* we're using a multi-lingual model (not .en)
* the fine-tuned model has been developed accordingly to [this](https://huggingface.co/blog/fine-tune-whisper.).

## Tests:
I have tested only with "medium" model, but should work also with other sizes supported by Whisper codebase.

Some additional work could be done, it takes time... willing to help if possible, but not everything is possible.
