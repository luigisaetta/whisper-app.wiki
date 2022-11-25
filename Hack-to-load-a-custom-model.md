25/11/2022: this hack is **NO more needed**.

I have refactored and rewritten the code, and you can load a custom model without any modification to Whisper codebase.

This is the code for the "hacked" load_model()

```
def load_model(name: str, device: Optional[Union[str, torch.device]] = None, download_root: str = None, in_memory: bool = False) -> Whisper:
    """
    Load a Whisper ASR model

    Parameters
    ----------
    name : str
        one of the official model names listed by `whisper.available_models()`, or
        path to a model checkpoint containing the model dimensions and the model state_dict.
    device : Union[str, torch.device]
        the PyTorch device to put the model into
    download_root: str
        path to download the model files; by default, it uses "~/.cache/whisper"
    in_memory: bool
        whether to preload the model weights into host memory

    Returns
    -------
    model : Whisper
        The Whisper ASR model instance
    """

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if download_root is None:
        download_root = os.getenv(
            "XDG_CACHE_HOME", 
            os.path.join(os.path.expanduser("~"), ".cache", "whisper")
        )

    if name in _MODELS:
        checkpoint_file = _download(_MODELS[name], download_root, in_memory)
    elif os.path.isfile(name):
        checkpoint_file = open(name, "rb").read() if in_memory else name
    elif name == "custom":
        # to avoid error
        pass
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    # custom hack here
    # beware: it doesn't seem to work with .en models
    if name == "custom":
        # new code
        print()
        print("---> Loading Custom Model...")
        print()

        dims = ModelDimensions(n_mels=80, n_audio_ctx=1500, n_audio_state=1024, 
            n_audio_head=16, n_audio_layer=24, n_vocab=51865, 
            n_text_ctx=448, n_text_state=1024, n_text_head=16, n_text_layer=24)

        # load the map_dict
        FILE_DICT = "map_dict.pkl"
        print("Reloading map_dict...")
        print()
        with open(FILE_DICT, 'rb') as f:
            map_dict = pickle.load(f)
        
        model = Whisper(dims)
        # we can make another hack here...
        MODEL_FILE_NAME = "medium-custom.pt"

        # last params if running on cpu
        state_dict_finetuned = torch.load(MODEL_FILE_NAME, map_location=torch.device('cpu'))

        # process (and remove model before any key name)
        print("Rebuild the state dict...")
        new_state_dict = {}
        n_except = 0
        for k in tqdm(map_dict.keys()):
            try:
                # must add "model." because I come from DDP
                new_state_dict[k] = state_dict_finetuned["model." + map_dict[k]]
            except:
                n_except += 1

        assert n_except == 0, "Rebuild state dict failed"

        model.load_state_dict(new_state_dict)

        print()
        print("---> Custom Model loaded")
        print()

    else:
        # old code
        with (io.BytesIO(checkpoint_file) if in_memory else open(checkpoint_file, "rb")) as fp:
            checkpoint = torch.load(fp, map_location=device)
        del checkpoint_file

        # modified here
        dims = ModelDimensions(**checkpoint["dims"])
    
        model = Whisper(dims)
        # we can make another hack here...
        model.load_state_dict(checkpoint["model_state_dict"])

    return model.to(device)
```