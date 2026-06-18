import os



def create_directories():

    directories = [
        'outputs',
        'outputs/plots',
        'outputs/reports',
        'outputs/metrics',
        'models',
        'data/processed'
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)