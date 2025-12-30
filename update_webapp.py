#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to update the web app to use the fixed model.
This script modifies 6_web_app.py to load fixed_model.pkl instead of best_model.pkl.
"""

import os
import sys
import re

def update_web_app():
    """Update the web app to use the fixed model."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    webapp_path = os.path.join(script_dir, '6_web_app.py')
    
    if not os.path.exists(webapp_path):
        print(f"Error: Web app file not found at {webapp_path}")
        return False
    
    # Read the web app file
    with open(webapp_path, 'r') as f:
        content = f.read()
    
    # Check if the file already uses fixed_model.pkl
    if "fixed_model.pkl" in content:
        print("Web app is already configured to use the fixed model.")
        return True
    
    # Replace the model path
    new_content = re.sub(
        r"model_path\s*=\s*os\.path\.join\(models_dir,\s*'best_model\.pkl'\)",
        "model_path = os.path.join(models_dir, 'fixed_model.pkl')  # Using fixed model",
        content
    )
    
    if new_content == content:
        print("Could not find the line to replace in the web app file.")
        return False
    
    # Create a backup of the original file
    backup_path = webapp_path + '.bak'
    with open(backup_path, 'w') as f:
        f.write(content)
    print(f"Created backup of web app at {backup_path}")
    
    # Write the updated file
    with open(webapp_path, 'w') as f:
        f.write(new_content)
    
    print(f"Successfully updated {webapp_path} to use the fixed model.")
    return True

def main():
    """Main function."""
    print("Updating web app to use fixed model...")
    
    # Check if fixed model exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fixed_model_path = os.path.join(script_dir, 'models', 'fixed_model.pkl')
    
    if not os.path.exists(fixed_model_path):
        print(f"Warning: Fixed model not found at {fixed_model_path}")
        print("Please run fix_model.py first.")
        
        user_input = input("Do you want to continue anyway? (y/n): ").strip().lower()
        if user_input != 'y':
            print("Operation cancelled.")
            return
    
    # Update the web app
    if update_web_app():
        print("\nWeb app updated successfully!")
        print("You can now run the web app with:")
        print("streamlit run 6_web_app.py")
    else:
        print("\nFailed to update the web app. Please modify 6_web_app.py manually:")
        print("1. Open 6_web_app.py in a text editor")
        print("2. Find the line: model_path = os.path.join(models_dir, 'best_model.pkl')")
        print("3. Change it to: model_path = os.path.join(models_dir, 'fixed_model.pkl')")

if __name__ == "__main__":
    main()