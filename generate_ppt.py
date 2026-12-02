from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

def create_presentation():
    prs = Presentation()
    
    # Title Slide
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "IndicSentix\nIndic Language Sentiment Analysis"
    subtitle.text = "Fine-tuning Transformer Models for 13 Indian Languages\nIncluding Code-Mixed & Romanized Text"

    # Slide 2: Problem Statement
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Problem Statement & Objective"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "Goal: Classify text reviews in various Indian languages into Positive or Negative sentiments."
    p = tf.add_paragraph()
    p.text = "Challenges:"
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Vast linguistic diversity and morphological richness."
    p.level = 2
    p = tf.add_paragraph()
    p.text = "Handling transliterated/code-mixed text (e.g., Gujarati typed in English)."
    p.level = 2
    p = tf.add_paragraph()
    p.text = "Solution: Fine-tune state-of-the-art Multilingual Transformer models to capture deep semantic context."
    p.level = 1

    # Slide 3: Dataset & Preprocessing
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Dataset & Preprocessing"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "Dataset: ai4bharat/IndicSentiment"
    p = tf.add_paragraph()
    p.text = "Covers 13 Indian languages including Hindi, Bengali, Tamil, Telugu, Gujarati, Marathi, etc."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Preprocessing Pipeline:"
    p.level = 0
    p = tf.add_paragraph()
    p.text = "Stripped invisible Unicode control characters and normalized whitespace."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Maintained punctuation to preserve sentiment signals."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Stratified train/val/test splits to maintain label distributions."
    p.level = 1

    # Slide 4: Transformer Architecture & Benchmarks
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Model Evaluation & Benchmarking"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "Benchmarked 4 state-of-the-art Transformer models on 2,028 held-out test samples:"
    p = tf.add_paragraph()
    p.text = "IndicBERT v2: 93.24% Accuracy (Winner)"
    p.level = 1
    p = tf.add_paragraph()
    p.text = "MuRIL: 91.52% Accuracy"
    p.level = 1
    p = tf.add_paragraph()
    p.text = "XLM-RoBERTa: 90.29% Accuracy"
    p.level = 1
    p = tf.add_paragraph()
    p.text = "mBERT: 81.51% Accuracy"
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Why IndicBERT v2? It is pre-trained extensively on Indic languages, providing the best semantic understanding with the lowest inference time (~10.7ms)."
    p.level = 0

    # Slide 5: The Web Application
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Streamlit Web Application"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "A real-time, interactive UI built with Streamlit."
    p = tf.add_paragraph()
    p.text = "Features:"
    p.level = 0
    p = tf.add_paragraph()
    p.text = "Dynamic language selection (13 languages supported)."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Demo examples provided for quick testing."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Real-time inference using the fine-tuned IndicBERT v2 model."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Outputs sentiment confidence scores with probability breakdown bars."
    p.level = 1

    # Slide 6: Handling Romanized & Code-Mixed Text
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Advanced Feature: Code-Mixed Transliteration"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "The Challenge: Users often type native languages using the English alphabet (e.g., 'kem chho' instead of 'કેમ છો')."
    p = tf.add_paragraph()
    p.text = "Tokenizers break this Romanized text into meaningless English subwords, ruining sentiment prediction."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "The Solution:"
    p.level = 0
    p = tf.add_paragraph()
    p.text = "Implemented is_romanized() to detect when input is >55% English characters."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Integrated Google Transliteration API to seamlessly convert Romanized words back to native scripts (e.g., Gujlish to Gujarati)."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Maintains punctuation and dynamically updates the UI to show the auto-transliterated text."
    p.level = 1

    # Slide 7: Conclusion
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    title = slide.shapes.title
    title.text = "Conclusion & Impact"
    body = slide.shapes.placeholders[1]
    tf = body.text_frame
    tf.text = "Achievements:"
    p = tf.add_paragraph()
    p.text = "Successfully built an end-to-end multilingual NLP pipeline."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Achieved 93%+ accuracy across 13 Indian languages."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Resolved edge cases for transliterated text, drastically improving usability for real-world scenarios."
    p.level = 1
    p = tf.add_paragraph()
    p.text = "Future Scope: Extending support to more dialects and scaling the deployment architecture."
    p.level = 0

    prs.save('d:/ML/internship/IndicSentix/reports/IndicSentix_Presentation.pptx')
    print("Presentation created successfully.")

if __name__ == '__main__':
    create_presentation()
