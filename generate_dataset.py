"""Create an offline, reproducible training dataset for MedicalChatbot.

The generated JSON intentionally keeps the project's existing format:
{"intents": [{"tag": ..., "patterns": [...], "responses": [...]}]}.
No web service, model, package, or external dataset is used.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

SEED = 20260821
PATTERNS_PER_DISEASE_INTENT = 52
OUTPUT_PATH = Path(__file__).resolve().parent / "Dataset" / "covid-19.json"

# Keep facts concise and educational.  These are response fields, not diagnoses.
DISEASES = [
    ("Influenza", ["influenza", "flu"], "a contagious viral respiratory illness", "a sudden fever, cough, sore throat, tiredness, and body aches", "respiratory droplets and close contact"),
    ("Common Cold", ["common cold", "cold"], "a common viral infection of the upper airways", "a runny or blocked nose, sneezing, sore throat, and cough", "respiratory droplets and contaminated hands or surfaces"),
    ("Dengue", ["dengue"], "a mosquito-borne viral illness", "fever, headache, body or joint pain, nausea, and sometimes rash", "bites from infected Aedes mosquitoes"),
    ("Malaria", ["malaria"], "a potentially serious parasitic disease", "fever, chills, sweating, headache, and fatigue", "bites from infected Anopheles mosquitoes"),
    ("Typhoid", ["typhoid", "typhoid fever"], "a bacterial infection that can affect the intestines and bloodstream", "prolonged fever, weakness, headache, stomach discomfort, or bowel changes", "food or water contaminated with the bacteria"),
    ("Cholera", ["cholera"], "a bacterial intestinal infection that can cause severe dehydration", "sudden watery diarrhea, vomiting, thirst, and weakness", "contaminated food or water"),
    ("Tuberculosis", ["tuberculosis", "tb"], "a bacterial infection that most often affects the lungs", "a persistent cough, fever, night sweats, weight loss, or tiredness", "airborne particles from a person with active lung disease"),
    ("Chickenpox", ["chickenpox", "chicken pox"], "a contagious viral illness caused by varicella", "an itchy blister-like rash, fever, tiredness, and reduced appetite", "close contact with an infected person or their rash"),
    ("Measles", ["measles"], "a highly contagious viral illness", "fever, cough, runny nose, red eyes, and a spreading rash", "airborne droplets from an infected person"),
    ("Hepatitis", ["hepatitis"], "inflammation of the liver with several possible causes", "tiredness, nausea, abdominal discomfort, dark urine, or yellowing of the skin or eyes", "the type; routes can include viruses, blood exposure, food, alcohol, or medicines"),
    ("Diabetes", ["diabetes"], "a condition in which blood glucose remains too high", "increased thirst, frequent urination, tiredness, blurred vision, or unexplained weight change", "risk factors and the type of diabetes; it is not spread person to person"),
    ("Hypertension", ["hypertension", "high blood pressure"], "persistently elevated blood pressure", "often no symptoms; severe elevation may be associated with headache, chest pain, or breathlessness", "risk factors such as family history, age, diet, inactivity, and some health conditions"),
    ("Asthma", ["asthma"], "a long-term condition in which the airways become inflamed and narrowed", "wheezing, cough, chest tightness, or shortness of breath", "triggers such as allergens, infections, exercise, smoke, or cold air"),
    ("Pneumonia", ["pneumonia"], "an infection that inflames air sacs in one or both lungs", "cough, fever, chills, chest pain, shortness of breath, and fatigue", "viruses, bacteria, fungi, or aspiration; some causes can spread between people"),
    ("HIV/AIDS", ["hiv", "hiv aids", "aids"], "HIV is a virus that weakens the immune system; AIDS is its most advanced stage", "fever, swollen glands, rash, tiredness, or no early symptoms; symptoms alone cannot diagnose HIV", "certain body fluids, including through unprotected sexual contact, shared injection equipment, and parent-to-child transmission without prevention"),
    ("Chikungunya", ["chikungunya"], "a mosquito-borne viral illness", "fever, marked joint pain, headache, tiredness, and rash", "bites from infected Aedes mosquitoes"),
    ("Jaundice", ["jaundice"], "yellowing of the skin and eyes caused by raised bilirubin; it is a sign, not a disease", "yellow skin or eyes, dark urine, pale stools, itching, tiredness, or abdominal discomfort", "the underlying cause, which may involve the liver, blood, or bile ducts"),
    ("Diarrhea", ["diarrhea", "diarrhoea", "loose motions"], "frequent loose or watery stools", "loose stools, cramps, urgency, nausea, and possible dehydration", "infections, food intolerance, medicines, or other health conditions"),
    ("Anemia", ["anemia", "anaemia"], "a condition in which the blood has too few healthy red blood cells or too little hemoglobin", "tiredness, weakness, pale skin, breathlessness, dizziness, or palpitations", "the cause, such as iron deficiency, blood loss, chronic disease, or inherited conditions"),
    ("Migraine", ["migraine", "migrane"], "a neurological headache disorder", "a recurring throbbing headache, nausea, sensitivity to light or sound, and sometimes visual symptoms", "a combination of genetic tendency and triggers; it is not contagious"),
]

INFO_TEMPLATES = [
    "What is {name}?", "Can you explain {name}?", "Tell me about {name}.", "I want to know about {name}.",
    "Give me an overview of {name}.", "What does {name} mean?", "What kind of illness is {name}?",
    "How does {name} affect the body?", "What causes {name}?", "How is {name} transmitted?",
    "Can {name} spread from person to person?", "Who is at risk of {name}?", "Is {name} serious?",
    "Can {name} be dangerous?", "What should I know about {name}?", "Please explain {name} in simple words.",
    "What are the basics of {name}?", "Could you describe {name}?", "I heard about {name}; what is it?",
    "What happens when someone has {name}?", "Why do people get {name}?", "Is {name} contagious?",
    "What is the difference between {name} and similar illnesses?", "Does {name} affect adults and children?",
    "How common is {name}?", "What is important to understand about {name}?", "Can you give information on {name}?",
    "I am confused about {name}.", "What should a beginner know about {name}?", "Tell me the main facts about {name}."
]
SYMPTOM_TEMPLATES = [
    "What are the symptoms of {name}?", "What symptoms does {name} cause?", "How can I recognize {name}?",
    "What are common signs of {name}?", "What should I look for if I suspect {name}?", "How does {name} usually feel?",
    "What are early symptoms of {name}?", "What are the first signs of {name}?", "Does {name} cause fever?",
    "Can {name} cause a rash?", "Does {name} cause body pain?", "Can {name} cause tiredness?",
    "What warning signs are linked with {name}?", "Which symptoms need urgent care with {name}?",
    "How do symptoms of {name} start?", "Are symptoms of {name} different in children?",
    "Can symptoms of {name} come and go?", "What are mild symptoms of {name}?", "What are severe symptoms of {name}?",
    "How long can {name} symptoms last?", "Could a headache be related to {name}?",
    "Could stomach problems happen with {name}?", "Can {name} make breathing difficult?",
    "What symptoms would make {name} more likely?", "How is {name} different from a cold by symptoms?",
    "What does a {name} rash look like?", "Can {name} cause dizziness?", "What are typical {name} symptoms?",
    "I have fever and feel unwell; could it be {name}?", "My symptoms resemble {name}; what signs matter most?"
]
TREATMENT_TEMPLATES = [
    "How is {name} treated?", "What treatment is used for {name}?", "What should someone with {name} do?",
    "How can {name} symptoms be managed?", "Is there a cure for {name}?", "Can {name} go away on its own?",
    "When should I see a doctor for {name}?", "What kind of clinician treats {name}?", "What care is needed for {name}?",
    "How do doctors manage {name}?", "What happens after a {name} diagnosis?", "Can I manage {name} at home?",
    "Do I need medicine for {name}?", "Should I rest if I have {name}?", "What should I avoid with {name}?",
    "What helps recovery from {name}?", "How quickly do people recover from {name}?", "Can {name} complications be treated?",
    "What follow-up is needed for {name}?", "What if {name} symptoms get worse?", "Is hospital care needed for {name}?",
    "How can I safely deal with suspected {name}?", "What supportive care helps with {name}?",
    "Can a healthcare professional help with {name}?", "What is the usual care plan for {name}?",
    "What should I discuss with a doctor about {name}?", "Does {name} need monitoring?", "How do I know if treatment for {name} is working?",
    "Are there safe ways to feel better with {name}?", "What are the treatment options for {name}?"
]
PREVENTION_TEMPLATES = [
    "How can I prevent {name}?", "How do I avoid {name}?", "What precautions help prevent {name}?",
    "How can I protect myself from {name}?", "What reduces the risk of {name}?", "Can {name} be prevented?",
    "Is there a vaccine for {name}?", "How can families prevent {name}?", "What hygiene helps prevent {name}?",
    "How do I stop {name} from spreading?", "What should I do after exposure to {name}?", "How can I protect others from {name}?",
    "What habits lower the chance of {name}?", "What travel precautions help with {name}?", "How can children be protected from {name}?",
    "How can I make my home safer from {name}?", "What public health steps prevent {name}?", "How do I reduce exposure to {name}?",
    "What should I avoid to lower {name} risk?", "Are there screening steps that prevent {name}?", "Can lifestyle changes lower {name} risk?",
    "What is the best way to prevent {name}?", "What daily precautions are useful for {name}?", "How can I prevent passing on {name}?",
    "What should caregivers know about preventing {name}?", "Does clean water help prevent {name}?", "Does handwashing help prevent {name}?",
    "How do I stay safe from {name}?", "Which prevention methods work for {name}?", "What can my community do to prevent {name}?"
]
TEST_TEMPLATES = [
    "How is {name} diagnosed?", "What test detects {name}?", "What tests are used for {name}?",
    "What blood test is used for {name}?", "How do doctors test for {name}?", "Can a doctor confirm {name}?",
    "Can symptoms alone diagnose {name}?", "When should I get tested for {name}?", "Where can I get tested for {name}?",
    "Is there a home test for {name}?", "How accurate are {name} tests?", "How soon can {name} be detected?",
    "What happens during a {name} test?", "Do I need a lab test for {name}?", "Which specialist can diagnose {name}?",
    "Can a scan diagnose {name}?", "Do I need repeat testing for {name}?", "What should I do before a {name} test?",
    "Are tests for {name} painful?", "How long do {name} test results take?", "What if a {name} test is positive?",
    "What if a {name} test is negative but symptoms continue?", "Can I test for {name} without symptoms?",
    "What information helps a doctor diagnose {name}?", "Is testing for {name} confidential?", "How is suspected {name} confirmed?",
    "What diagnostic methods are used for {name}?", "Should I ask for a {name} test?", "Can a clinic check for {name}?",
    "How do healthcare professionals rule out {name}?"
]

def normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"[^\w\s]", "", text)

def choose_name(aliases: list[str], index: int) -> str:
    return aliases[index % len(aliases)]

def make_patterns(templates: list[str], aliases: list[str], limit: int, kind: str) -> list[str]:
    """Build useful paraphrases, including a controlled small set of informal input."""
    result: list[str] = []
    for index, template in enumerate(templates):
        result.append(template.format(name=choose_name(aliases, index)))
    informal_by_kind = {
        "Info": ["what is {name}", "tell me abt {name}", "need info on {name}", "is {name} bad", "can {name} be dangerous", "please explain {name}", "what causes {name}", "is {name} contagious", "{name} info", "i am worried about {name}", "how serious is {name}", "can i get {name}", "what is {name} illness", "{name} basics", "why do people get {name}", "is {name} common", "{name} meaning", "is {name} real serious", "about {name}", "{name} overview", "what happens with {name}", "need to know {name}", "what does {name} do", "explain this {name}"],
        "Symptoms": ["what r {name} symptoms", "{name} symptoms?", "how do i know if i have {name}", "signs of {name}", "does {name} cause fever", "can {name} cause pain", "what does {name} feel like", "early signs {name}", "symptoms for {name}", "is this a {name} symptom", "what to look for {name}", "{name} warning signs", "could my fever be {name}", "does {name} cause rash", "{name} signs", "how does {name} start", "bad symptoms of {name}", "mild {name} symptoms", "can {name} cause tiredness", "do children get {name} symptoms", "{name} symptom list", "feeling sick could it be {name}", "does {name} hurt", "what are first {name} signs"],
        "Treatment": ["how is {name} treated", "{name} treatment?", "what do i do for {name}", "can {name} be cured", "help with {name}", "need care for {name}", "what helps {name}", "doctor treatment for {name}", "is {name} treatable", "how to recover from {name}", "what medicine for {name}", "can i stay home with {name}", "when to see doctor {name}", "{name} getting worse", "how long to recover {name}", "care for {name}", "what is done for {name}", "how manage {name}", "can hospital treat {name}", "need help for {name}", "does {name} need medicine", "support for {name}", "what should i avoid with {name}", "how do doctors treat {name}"],
        "Precaution": ["how to avoid {name}", "prevent {name}", "how to stay safe from {name}", "{name} prevention", "can i protect from {name}", "stop {name} spreading", "how not to get {name}", "avoid catching {name}", "what precautions {name}", "reduce {name} risk", "keep family safe from {name}", "can vaccine prevent {name}", "protect kids from {name}", "{name} safety tips", "how to lower {name} risk", "ways to prevent {name}", "prevent passing {name}", "avoid exposure to {name}", "how can home prevent {name}", "daily prevention {name}", "{name} protection", "do masks prevent {name}", "does handwashing prevent {name}", "how do i not get {name}"],
        "Test/Diagnosis": ["{name} test?", "can a doctor test for {name}", "how to test {name}", "is there a {name} test", "diagnosis of {name}", "can blood test find {name}", "how confirm {name}", "do i need test for {name}", "where to test {name}", "when to get tested {name}", "can symptoms diagnose {name}", "{name} testing", "what lab test {name}", "how does doctor know {name}", "check for {name}", "can clinic test {name}", "is {name} test accurate", "how fast {name} test", "what happens in {name} test", "positive {name} test", "test negative but {name} symptoms", "can i test at home {name}", "diagnostic test {name}", "rule out {name}"],
    }
    informal = informal_by_kind[kind]
    for index, template in enumerate(informal):
        result.append(template.format(name=choose_name(aliases, index)))
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in result:
        item = re.sub(r"\s+", " ", item).strip()
        key = normalize(item)
        if item and key not in seen:
            seen.add(key)
            cleaned.append(item)
        if len(cleaned) == limit:
            break
    return cleaned

def responses(name: str, description: str, symptoms: str, transmission: str, kind: str) -> list[str]:
    urgent = "Seek urgent medical attention for severe trouble breathing, chest pain, confusion, fainting, severe dehydration, uncontrolled bleeding, or rapidly worsening symptoms."
    if kind == "Info":
        return [
            f"{name} is {description}.", f"{name} can range from mild to serious, so symptoms and risk factors matter.",
            f"{name} may be linked to {transmission}. A clinician can provide advice for an individual's situation.",
            f"Learning the common signs and prevention measures for {name} can help you seek care appropriately.",
            f"This chatbot provides general education about {name}; it cannot confirm whether someone has it.",
            f"If you are concerned about {name}, discuss your symptoms and medical history with a qualified healthcare professional."
        ]
    if kind == "Symptoms":
        return [
            f"Common symptoms associated with {name} can include {symptoms}.",
            f"Symptoms vary between people, and many of these symptoms can have causes other than {name}.",
            f"A symptom pattern alone cannot diagnose {name}; a healthcare professional can assess persistent or concerning symptoms.",
            f"Track when symptoms began, their severity, and any exposures to help a clinician evaluate you.", urgent,
            f"If symptoms are severe, new, or getting worse, seek prompt medical evaluation rather than relying on a chatbot."
        ]
    if kind == "Treatment":
        return [
            f"Treatment for {name} depends on the cause, severity, age, and other health conditions, and should be guided by a qualified healthcare professional.",
            f"A clinician may recommend monitoring, supportive care, tests, or condition-specific treatment for {name}.",
            f"Do not start, stop, or change prescribed medicines based only on chatbot advice.",
            f"Rest, fluids, and symptom monitoring may be appropriate for some illnesses, but they are not a substitute for medical assessment.", urgent,
            f"Contact a healthcare professional if you think you may have {name}, especially if you are pregnant, immunocompromised, very young, older, or have severe symptoms."
        ]
    if kind == "Precaution":
        return [
            f"Ways to reduce {name} risk depend on how it occurs: {transmission}.",
            f"Use locally recommended prevention measures and keep routine vaccines or screening up to date when applicable.",
            f"Good hygiene, clean food and water where relevant, and avoiding known exposures can lower risk for many infections.",
            f"For personal prevention advice about {name}, a healthcare professional can consider your location, health history, and exposures.",
            f"If you may have been exposed to {name}, ask a clinician or local public-health service about timely next steps."
        ]
    return [
        f"{name} is diagnosed by a healthcare professional using symptoms, medical history, examination, and appropriate tests.",
        f"Symptoms alone cannot reliably confirm {name}; the right test depends on timing and the possible cause.",
        f"A clinician can explain which tests are appropriate for {name} and how to interpret the results.",
        f"Seek medical advice promptly if you have severe symptoms or a relevant exposure and are worried about {name}.",
        f"Do not delay urgent care while waiting for an online answer or self-interpreting a test result."
    ]

GENERAL_INTENTS = {
    "Greeting": (["Hi", "Hello", "Hey", "Good morning", "Good evening", "Hi there", "Hello health assistant", "Hey there"], ["Hello! I am an educational health assistant. How can I help?", "Hi! I can share general health information, but I cannot diagnose conditions.", "Hello. Tell me which health topic you would like to learn about.", "Hi there! For urgent symptoms, please contact local emergency services or a healthcare professional.", "Welcome. I can provide concise, general health education."]),
    "Help": (["What can you help with?", "How do I use this chatbot?", "What questions can I ask?", "Can you help me with a health question?", "Help", "What do you know about?", "What can I ask you?", "I need help using this"], ["You can ask general questions about listed conditions, symptoms, prevention, testing, and when to seek care.", "I provide educational information, not a diagnosis or a replacement for a healthcare professional.", "For emergencies or severe symptoms, contact local emergency services or seek urgent medical care.", "Try a specific question such as 'What are dengue symptoms?' or 'How is asthma diagnosed?'.", "I cannot prescribe medicines or make a personal diagnosis."]),
    "General Doctor Advice": (["When should I see a doctor?", "Do I need medical advice?", "Should I go to a clinic?", "How do I prepare for a doctor visit?", "What should I tell my doctor?", "I am worried about my symptoms", "When is a symptom urgent?", "Can a doctor help me?"], ["A qualified healthcare professional can assess symptoms in context and recommend the right tests or treatment.", "Seek urgent medical care for severe trouble breathing, chest pain, fainting, confusion, severe bleeding, or rapidly worsening symptoms.", "For a visit, note symptom timing, severity, medicines, allergies, medical conditions, and relevant exposures.", "If a symptom is persistent, worsening, or concerning, arranging a clinical evaluation is a sensible next step.", "This chatbot cannot diagnose; a doctor can assess you directly."]),
    "General Hygiene": (["Why is handwashing important?", "How do I wash my hands properly?", "How can I prevent infections at home?", "What hygiene habits keep me healthy?", "How do I keep food safe?", "How can I use clean water safely?", "How do I reduce germ spread?", "Tell me about hygiene"], ["Wash hands with soap and clean running water, especially before food preparation and after using the toilet.", "Use safe drinking water, cook food thoroughly, and keep raw and cooked foods separate.", "Cover coughs and sneezes, clean frequently touched surfaces, and stay home when ill when possible.", "Follow local public-health guidance and recommended vaccinations.", "Hygiene reduces many infection risks but does not replace medical care when symptoms are severe or persistent."]),
}

def expand_general(seed_patterns: list[str], tag: str) -> list[str]:
    prefixes = ["", "Please tell me ", "Can you explain ", "I would like to know ", "Quick question: ", "help me understand "]
    results = list(seed_patterns)
    for item in seed_patterns:
        stem = item.rstrip("?.!").lower()
        for prefix in prefixes[1:]:
            if prefix.lower() not in stem:
                results.append(prefix + stem)
    # Intent-specific short forms make the non-disease classes recognizable.
    results.extend({"Greeting": ["hello!", "hey assistant", "hi  there"], "Help": ["help me", "chatbot help", "what do you do"], "General Doctor Advice": ["doctor advice please", "should i get checked", "need a doctor"], "General Hygiene": ["hygiene tips", "how to stay clean", "prevent germs"]}[tag])
    seen = set()
    return [x for x in results if not (normalize(x) in seen or seen.add(normalize(x)))]

def build_dataset() -> dict:
    random.seed(SEED)
    intents = []
    template_groups = [("Info", INFO_TEMPLATES), ("Symptoms", SYMPTOM_TEMPLATES), ("Treatment", TREATMENT_TEMPLATES), ("Precaution", PREVENTION_TEMPLATES), ("Test/Diagnosis", TEST_TEMPLATES)]
    for display, aliases, description, symptom_text, transmission in DISEASES:
        for suffix, templates in template_groups:
            patterns = make_patterns(templates, aliases, PATTERNS_PER_DISEASE_INTENT, suffix)
            response_kind = "Test" if suffix == "Test/Diagnosis" else suffix
            intents.append({"tag": f"{display} {suffix}", "patterns": patterns, "responses": responses(display, description, symptom_text, transmission, response_kind)})
    for tag, (patterns, answer_set) in GENERAL_INTENTS.items():
        intents.append({"tag": tag, "patterns": expand_general(patterns, tag), "responses": answer_set})
    return {"intents": intents}

def main() -> None:
    dataset = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = sum(len(intent["patterns"]) for intent in dataset["intents"])
    print(f"Wrote {OUTPUT_PATH}")
    print(f"Generated {len(dataset['intents'])} intents and {total} question patterns (seed={SEED}).")

if __name__ == "__main__":
    main()
