


 The current invention belongs to the domain of medical informatics and artificial intelligence. More specifically, the invention concerns a computer-implemented and hardware-supported clinical decision support system for predictive staging of lung cancer through supervised machine learning.



Lung Cancer is a leading cause of death related to cancer globally, mainly due to the late diagnosis of the disease and a poor assessment of the stage of disease. Traditional methods used for stage determination include imaging studies, the histopathological analysis of tissue samples and clinician experience; however, these traditional methods are all time-consuming, depend upon the subjective judgement of the evaluating physician and have a considerable degree of inter-observer variability. Existing computer-aided diagnostic systems primarily focus on the detection of lung nodules and/or binary classification of whether or not cancer is present; as a result, very few systems are designed to provide an accurate forecast of the stage of cancer.
In recent years, many machine-learning techniques have shown promise in the analysis of medical data; however, the majority of the publicly available methods are implemented solely in software and there is still little development of these methods into electronic technologies that can be integrated into the day-to-day clinical practice of physicians. Additionally, there have been few systems that incorporate adaptive learning or provide real-time decision support, so current computer-aided diagnostic systems are most frequently static models. There is still a need for an agile, hardware integrated solution that will utilize supervised machine learning to forecast the stages of lung cancer in order to help clinicians provide timely presentations of patients and provide them with personalized treatment plans.

3.	Summary of the invention:

This invention is designed to overcome the limitations discussed above by providing an integrated hardware and software solution for predictive staging of lung cancer using the LUCAS-PS (LUng CAncer Staging – Predictive System). It includes dedicated computing hardware in addition to a hybrid supervised machine learning framework that combines Support Vector Machines (SVM) and regression models to analyze multi-modal patient data and make accurate predictions about the stage of lung cancer stages.

The LUCAS-PS provides automated data preprocessing, feature extraction, modelling and adaptive learning modules within a single solution, along with a graphical user interface oriented towards clinicians. The system may be implemented as a stand-alone medical device, or as an addition to existing hospital information systems to support improved accuracy in diagnosis and clinical decision making.

4.	Description of the invention: (including flow diagram, results, etc.)

4.1 System Architecture

LUCAS-PS comprises:

A data acquisition module configured to receive patient clinical data, imaging-derived features, and pathological parameters

A computing unit including at least one processor and memory

A machine learning engine implementing supervised learning algorithms

A decision support module for lung cancer stage prediction

A display interface for presenting results to clinicians

4.2 Methodology Flow

Collection of patient data from electronic health records and diagnostic systems

Data preprocessing including normalization, missing value handling, and noise reduction

Feature extraction and selection

Training of supervised machine learning models using historical datasets

Stage prediction using trained models

Output of predicted lung cancer stage and progression likelihood

4.3 Results and Advantages

Experimental evaluation using retrospective patient datasets demonstrated improved staging accuracy compared to conventional rule-based systems. The system enables early identification of disease progression and supports personalized treatment planning.

5.	Claim:

Claim 1: A computer-implemented system for predictive staging of lung cancer comprising a processor, memory, data acquisition module, and display interface, wherein the processor executes supervised machine learning models to forecast lung cancer stages based on patient data.

Claim 2: The system of claim 1, wherein the supervised machine learning models include Support Vector Machines and regression-based predictive models.

Claim 3: The system of claim 1, wherein the system is integrated with hospital information systems.

Claim 4: A method for predictive staging of lung cancer comprising receiving patient data, preprocessing the data, applying supervised machine learning models, and generating lung cancer stage predictions.

6.	Abstract:
The present invention discloses LUCAS-PS, an integrated hardware–software system and method for predictive staging of lung cancer using supervised machine learning. The system processes multi-modal patient data through supervised learning models implemented on dedicated computing hardware to generate accurate cancer stage predictions, thereby supporting clinical decision-making and personalized treatment planning.
7.	Drawing 

8.	Additional Embodiments and Modifications
The system may be extended to incorporate deep learning models, cloud-based deployment, and real-time data streaming. Variations in hardware configuration and data sources may be implemented without departing from the scope of the invention.
