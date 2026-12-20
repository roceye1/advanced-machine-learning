# Advanced Machine Learning

Graduate coursework, Kent State University, MS in Business Analytics.

| Project | Question | Result |
|---|---|---|
| Sentiment classification (R, Keras) | Which network design works best on 50,000 IMDB reviews? | Nine models compared. Best test accuracy 88.16% |
| Image classification (Python, TensorFlow) | When does a pretrained model beat one built from scratch? | With 2,000 training images: 96.4% pretrained, 77.0% from scratch |
| Time series forecasting (Python, TensorFlow) | Can recurrent networks forecast temperature 24 hours ahead? | Selected GRU model: 2.30°C test error, baseline 2.50°C |
| [Final project: galaxy classification](Final_Project/) (Python, TensorFlow, Optuna) | Does automated tuning or early stopping give more accuracy per GPU-hour? | Tuning added about 0.015 macro-F1; training 30 epochs reached 0.792, beating every tuned model with less GPU time |

Each folder holds the code, the saved results and a short report.
