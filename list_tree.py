# save as list_tree.py
import os
import sys

IGNORE_DIRS = {"myenv"}

def print_tree(root, prefix=""):
    items = sorted(os.listdir(root))
    for i, name in enumerate(items):
        if name in IGNORE_DIRS:
            continue
        path = os.path.join(root, name)
        connector = "└── " if i == len(items) - 1 else "├── "
        print(prefix + connector + name)
        if os.path.isdir(path):
            extension = "    " if i == len(items) - 1 else "│   "
            print_tree(path, prefix + extension)

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    print(os.path.basename(root))
    print_tree(root)