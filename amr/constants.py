"""Configuration of the method (DCASE 2025 Task 2, frozen BEATs-iter3)."""

SR = 16000

DEV_MACHINES = ["ToyCar", "ToyTrain", "bearing", "fan", "gearbox", "slider", "valve"]
EVAL_MACHINES = ["AutoTrash", "BandSealer", "CoffeeGrinder", "HomeCamera",
                 "Polisher", "ScrewFeeder", "ToyPet", "ToyRCCar"]

# BEATs patch grid: 8 frequency components of dimension 768.
N_COMPONENTS = 8
COMPONENT_DIM = 768

# Adjacent-pair grouping of the components: {1,2}, {3,4}, {5,6}, {7,8}.
GROUPS = [(i, i + 1) for i in range(0, N_COMPONENTS, 2)]

R_SRC = 0.25       # fraction of source normals kept by the coreset
TOP_K = 2          # number of largest group distances averaged into the score
CLIP_SECONDS = 10  # input length in seconds

EPS = 1e-9
