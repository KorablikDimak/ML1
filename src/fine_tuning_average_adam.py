from train import run_experiment

if __name__ == "__main__":
    run_experiment(experiment_name="fine_tuning_average_adam", pretrained=True, use_ema=True)
