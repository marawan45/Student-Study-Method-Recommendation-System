# 📚 Student Study Method Recommendation System

A machine learning-powered application that recommends personalized study methods for students based on their learning profiles, academic performance, and study habits. The system combines classification algorithms with clustering techniques to provide intelligent recommendations and insights.

## 🎯 Overview
<img width="1392" height="908" alt="image" src="https://github.com/user-attachments/assets/f1763a75-259a-4dca-8588-386273ef9604" />

This project leverages machine learning to help students optimize their learning by recommending the most effective study methods tailored to their individual characteristics. The system analyzes factors such as learning style, grade level, focus span, motivation level, and performance to suggest one of five evidence-based study methods:

- **Flashcards**: Spaced repetition and active recall
- **Mind Maps**: Visual organization and connection of concepts
- **Group Study**: Collaborative learning and peer discussion
- **Pomodoro**: Time-boxed focused study sessions with breaks
- **Practice Quizzes**: Active testing and self-assessment

## ✨ Features

- **Personalized Recommendations**: ML-powered predictions based on 8+ student features
- **Cluster Analysis**: Groups students with similar learning profiles for comparative insights
- **Interactive Web Interface**: Built with Streamlit for easy deployment and use
- **Model Ensemble**: Combines Random Forest, Neural Networks, and Logistic Regression
- **Data Balancing**: Implements SMOTE to handle class imbalance
- **Feature Importance Analysis**: Identifies which factors most influence study method selection
- **Real-time Predictions**: Instant recommendations with cluster-based insights

## 🛠️ Technology Stack

- **Python 3.x**
- **Machine Learning**: scikit-learn, imbalanced-learn
- **Deep Learning**: MLPClassifier (Neural Networks)
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Web Framework**: Streamlit
- **Model Persistence**: joblib

## 📊 Models & Techniques

### Classification Models
1. **Random Forest Classifier**: Ensemble decision trees with hyperparameter tuning
2. **Neural Network (MLP)**: Multi-layer perceptron with 64-32 hidden units
3. **Logistic Regression**: Linear model with class balancing
4. **Voting Classifier**: Soft voting ensemble combining all three models

### Clustering
- **KMeans**: Groups students into 5 clusters based on similar study profiles
- **PCA Visualization**: 2D projection of high-dimensional student data

### Data Processing
- **OneHot Encoding**: Categorical feature transformation
- **Standard Scaling**: Numerical feature normalization
- **SMOTE**: Synthetic Minority Over-sampling Technique for class balance




## 🚀 Getting Started

### Prerequisites

```bash
pip install streamlit pandas numpy scikit-learn imbalanced-learn joblib seaborn matplotlib
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/student-study-recommendation.git
cd student-study-recommendation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Generate the dataset (if needed):
```bash
python Generating_data.py
```

4. Train the models:
```bash
python "Student Study Recommendation Model(classification and clustering).py"
```

5. Run the Streamlit app:
```bash
streamlit run app.py
```

## 💻 Usage

### Web Application

1. Launch the Streamlit app
2. Use the sidebar to input student information:
   - Grade Level (High School, Undergrad, Postgrad)
   - Learning Style (Visual, Auditory, Reading/Writing, Kinesthetic)
   - Focus Span (Short, Medium, Long)
   - Preferred Study Time (Morning, Afternoon, Night)
   - Age, Study Hours, Motivation Level, Performance
3. View the recommended study method
4. Explore cluster insights and similar student profiles
5. Analyze feature importance to understand key factors

### Model Training

Run the classification and clustering script to train models with hyperparameter tuning:

```bash
python "Student Study Recommendation Model(classification and clustering).py"
```

For ensemble model training:

```bash
python "Student Study Recommendation Model(advanced techniques).py"
```

## 📈 Model Performance

The Random Forest classifier achieves the best performance with:
- **Accuracy**: ~85-90% on test set (after SMOTE balancing)
- **Grid Search Optimization**: Tuned for n_estimators, max_depth, min_samples_split
- **Class Balance**: SMOTE ensures fair representation of all study methods

Feature importance analysis reveals that **Performance**, **Motivation Level**, and **Learning Style** are the most influential factors in determining optimal study methods.

## 🎨 Visualizations

The application provides several visualizations:
- Confusion matrices for model evaluation
- Feature importance bar charts
- KMeans cluster distribution in 2D (PCA)
- Study method distribution within clusters
- Interactive bar charts for cluster insights

## 📊 Dataset

The synthetic dataset contains 10,000 student records with:
- **Features**: Age, Grade Level, Learning Style, Study Hours, Focus Span, Motivation Level, Preferred Time, Performance
- **Target**: Recommended Study Method (5 classes)
- **Distribution**: Realistically weighted based on educational patterns
- **Logic**: Rule-based generation simulating expert recommendations

## 🔬 Future Enhancements

- [ ] Real student data integration
- [ ] Deep learning models (LSTM, Transformer)
- [ ] A/B testing framework for recommendation validation
- [ ] Mobile application development
- [ ] Multi-language support
- [ ] Study progress tracking and adaptive recommendations
- [ ] Integration with learning management systems (LMS)
- [ ] Explainable AI features (SHAP values)

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- Marwan eslam oda - Initial work

## 🙏 Acknowledgments

- scikit-learn documentation and community
- Streamlit for the excellent web framework
- Educational research on effective study methods
- Open-source machine learning community

