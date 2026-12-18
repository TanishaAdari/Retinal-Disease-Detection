
import h5py
import os

def debug_h5(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    print(f"\n--- Debugging {file_path} ---")
    with h5py.File(file_path, 'r') as f:
        if 'model_config' in f.attrs:
            config = f.attrs['model_config']
            if isinstance(config, bytes):
                config = config.decode('utf-8')
            
            # Print a snippet around "axis"
            index = config.find('"axis"')
            if index != -1:
                print(f"Snippet: ... {config[index:index+20]} ...")
                # Look specifically for axis": [3]
                if '"axis": [3]' in config:
                    print("Found: '\"axis\": [3]'")
                else:
                    print("Did NOT find: '\"axis\": [3]' exactly.")
            else:
                print("Could not find '\"axis\"' string.")
        else:
            print("No model_config found.")

if __name__ == "__main__":
    debug_h5("training_v2/models/retinal_classifier.h5")
