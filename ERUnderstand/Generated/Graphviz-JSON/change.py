import os
import json

folder = 'Dataset/Generated/Graphviz-JSON/med-pk'

for filename in os.listdir(folder):
    old_path = os.path.join(folder, filename)

    if os.path.isfile(old_path):  # make sure it's a file
        # Example: replace "old" with "new" in the filename
        new_filename = filename.replace("_anon", "")
        new_path = os.path.join(folder, new_filename)

        os.rename(old_path, new_path)