# Train the primary own CNN, then evaluate the test split once.

set_seed(SEED)
model_64 = YearbookCNN()
n_params = sum(p.numel() for p in model_64.parameters())
print("OwnCNN parameters: %d" % n_params)
if n_params >= 300_000:
    raise RuntimeError("own CNN is over the 300k parameter budget")
own_64_report = fit_or_load(
    model_64, "own_cnn_v2_64", IMG_SIZE, "own", OWN_EPOCHS, OWN_LR, OWN_PATIENCE,
)
print("test MAE", round(own_64_report["MAE"], 3))
