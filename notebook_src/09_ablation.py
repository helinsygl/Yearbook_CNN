# Resolution ablation: keep all settings fixed and change only input size.

set_seed(SEED)
model_96 = YearbookCNN()
own_96_report = fit_or_load(
    model_96, "own_cnn_v2_96", ABLATION_IMG_SIZE, "own", OWN_EPOCHS, OWN_LR, OWN_PATIENCE,
)
print("ablation 96px test MAE", round(own_96_report["MAE"], 3))
