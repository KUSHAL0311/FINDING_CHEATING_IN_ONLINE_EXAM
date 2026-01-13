Python Version Used : Python 3.10.0

Install Dependancy Packages : Check requirements.txt

General Folder Structure :
-----------------------
├── models/
│   ├── L2CSNet_gaze360.pkl              # Pre-trained L2CSNet model for gaze estimation
│   ├── <latestModel>.pkl      # Replace Latest Model 
│   └── distance_xy.csv                  # Calibration file mapping pixel to cm distance

Convert .webm vids to .mkv (ffmpeg_convert.py):
-----------------------------------------------
Script used to convert the video files ( from .webm to .mkv )

to run : python ffmpeg_convert.py --input <inputFolder > --output <outputFolder>

Live Video Labelling (videoLabel_app.py) :
-----------------------------------------
Script used to annotate a label on live running video and review and change and save the annotations

note : 
 - if video is not uploaded or displayed , refresh the web app and upload again ,
 - Maintain Version for datas , files

Get Training Data for Quadrant (training.py): 
---------------------------------------------
Script use to train a data with help of annoatated data csv and by giving video files directory 
it maps and get the raw feature dataset (prev 5 & next 5 frames )of video without saving the frames 

note : 
- Versions / history of annotation which already trained will be in "annotations_hist"  folder and videos 
already trained will be in "trained_videos" folder 
and use "current_training_vids" for any new vids come in and put annotations in current directory 

Always maintain this folder structure to avoid overwriting trained data or annotation histories.
And Maintain Version for datas , files as well as Model 

Train and Get Model (<model_name>_model.py):
------------------------------------------
This script trains and evaluates a based on the model script to detect cheating behavior from video-based feature data. It performs data preprocessing, SMOTE-based balancing, model training, and evaluation — then saves all outputs (model, plots, and report) in a structured, timestamped folder system for easy version tracking.

**Output Folder Structure Example:**

modelOutputs/
└── 2025-11-05/                         # Folder for today’s date
    └── 14-32-18/                       # Timestamped subfolder (HH-MM-SS)
        ├── decision_tree_model_2025-11-05_14-32-18.pkl      # Saved model
        ├── model_report_2025-11-05_14-32-18.txt              # Accuracy & metrics report
        └── plots/                                            # All visualization files
            ├── feature_importance_2025-11-05_14-32-18.png
            └── decision_tree_2025-11-05_14-32-18.png


Each run creates a new timestamped directory under the current date, ensuring organized storage of models and their corresponding results.

To check Model Accuracy on Untrained Vids(frame_compare.py):
------------------------------------------------------------
The script is to check the accuracy on untrained video 

Input Required : Untrained Annotations.csv , Latest model , Video 

and the script will display the results and user can review and correct it and use it for future trainings


Run Model Based on sampling Rate (test_quad.py):
------------------------------------------------
 The script Runs and displays the result and feature datas based on the FPS given by the user 

 Html Codes is used templates_quad_app


Get Selective Frame / Timing Results(selective_run.py):
-------------------------------------------------------

Script Used to Run on specific Timing ( from and to ) and Frames ( from and to ) and process for that specific timing display the frames and results below 


Input Required : Latest model , Video 
