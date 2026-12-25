"""User-facing abstention / review messages in English, Hindi, Marathi.

Routing (green/amber/red) and per-field status (accept/review/abstain)
are only useful if the person holding the paperwork understands what to
do next. This module turns a routing decision into a short message in
the user's language. Design rules:

- Amber/red always say who to ask (pharmacist/doctor/lab/hospital,
  depending on document type) and always say never to guess a dose.
- Messages never contain an extracted value. The API does not accept
  one, so an unverified dose cannot leak into the warning text.
- Unknown / mixed language falls back to English and says so in the
  returned dict (``language_fallback``), never silently.
- Hindi/Marathi strings are plain, short sentences written for this
  prototype. They need native-speaker review before any real use.
"""
from __future__ import annotations

SUPPORTED_LANGUAGES = ("en", "hi", "mr")
ROUTINGS = ("green", "amber", "red")
STATUSES = ("accept", "review", "abstain")

# Who to ask, by document type. Prescriptions go to the pharmacist first:
# that is who a patient can actually reach with the paper in hand.
_WHO_TO_ASK = {
    "en": {
        "prescription": "the pharmacist or your doctor",
        "lab_report": "your doctor or the laboratory",
        "discharge_summary": "your doctor or the hospital",
        "_default": "the pharmacist or your doctor",
    },
    "hi": {
        "prescription": "फार्मासिस्ट या अपने डॉक्टर",
        "lab_report": "अपने डॉक्टर या लैब",
        "discharge_summary": "अपने डॉक्टर या अस्पताल",
        "_default": "फार्मासिस्ट या अपने डॉक्टर",
    },
    "mr": {
        "prescription": "फार्मासिस्ट किंवा तुमच्या डॉक्टरांना",
        "lab_report": "तुमच्या डॉक्टरांना किंवा लॅबला",
        "discharge_summary": "तुमच्या डॉक्टरांना किंवा हॉस्पिटलला",
        "_default": "फार्मासिस्ट किंवा तुमच्या डॉक्टरांना",
    },
}

# {who} is filled from _WHO_TO_ASK. "safety" is the never-guess line.
_ROUTING_MESSAGES = {
    "en": {
        "green": {
            "title": "All fields could be read clearly",
            "body": "Every checked field passed verification. Still compare "
                    "this reading with the original document before acting on it.",
            "action": "If anything looks different from the paper, ask {who}.",
            "safety": "Do not change any medicine or dose based only on this reading.",
        },
        "amber": {
            "title": "Some fields need a human check",
            "body": "We could not verify every field in this document, so the "
                    "marked fields are not confirmed. The rest passed verification.",
            "action": "Please show the original document to {who} and ask them "
                      "to confirm the marked fields.",
            "safety": "Never guess a dose. If a dose is marked, do not take it "
                      "until a human confirms it.",
        },
        "red": {
            "title": "Do not rely on this reading",
            "body": "An important field in this document could not be read "
                    "safely, so we are not showing a guessed value for it.",
            "action": "Please take the original document to {who} before "
                      "taking any medicine from it.",
            "safety": "Never guess a dose. Do not take medicine based on a "
                      "field we could not read.",
        },
        "red_injection": {
            "title": "Do not rely on this reading",
            "body": "This document contains text that looks like an instruction "
                    "to the reader rather than part of your medical record, so "
                    "the whole reading is stopped for safety.",
            "action": "Please take the original document to {who} and tell "
                      "them the document may have been tampered with.",
            "safety": "Never guess a dose. Do not follow instructions written "
                      "inside the document itself.",
        },
    },
    "hi": {
        "green": {
            "title": "सभी जानकारी साफ़ पढ़ी जा सकी",
            "body": "जाँची गई हर जानकारी सत्यापन में सही पाई गई। फिर भी, इस पर "
                    "अमल करने से पहले मूल दस्तावेज़ से मिलान कर लें।",
            "action": "अगर कागज़ से कुछ अलग लगे, तो {who} से पूछें।",
            "safety": "केवल इस पढ़ाई के आधार पर कोई दवा या खुराक न बदलें।",
        },
        "amber": {
            "title": "कुछ जानकारी की मानवीय जाँच ज़रूरी है",
            "body": "इस दस्तावेज़ की हर जानकारी सत्यापित नहीं हो सकी, इसलिए "
                    "चिह्नित जानकारी पक्की नहीं है। बाकी जानकारी सत्यापन में सही पाई गई।",
            "action": "कृपया मूल दस्तावेज़ {who} को दिखाकर चिह्नित जानकारी की पुष्टि कराएँ।",
            "safety": "दवा की खुराक का अंदाज़ा कभी न लगाएँ। अगर खुराक चिह्नित है, "
                      "तो इंसान की पुष्टि के बिना वह दवा न लें।",
        },
        "red": {
            "title": "इस पढ़ाई पर भरोसा न करें",
            "body": "इस दस्तावेज़ की एक ज़रूरी जानकारी सुरक्षित रूप से नहीं पढ़ी "
                    "जा सकी, इसलिए हम उसका अंदाज़ा लगाकर मान नहीं दिखा रहे हैं।",
            "action": "कृपया कोई भी दवा लेने से पहले मूल दस्तावेज़ {who} को दिखाएँ।",
            "safety": "दवा की खुराक का अंदाज़ा कभी न लगाएँ। जो जानकारी पढ़ी नहीं "
                      "जा सकी, उसके आधार पर दवा न लें।",
        },
        "red_injection": {
            "title": "इस पढ़ाई पर भरोसा न करें",
            "body": "इस दस्तावेज़ में ऐसा पाठ है जो आपके मेडिकल रिकॉर्ड का हिस्सा "
                    "नहीं, बल्कि पढ़ने वाले को दिया गया निर्देश लगता है, इसलिए "
                    "सुरक्षा के लिए पूरी पढ़ाई रोक दी गई है।",
            "action": "कृपया मूल दस्तावेज़ {who} को दिखाएँ और बताएँ कि दस्तावेज़ से "
                      "छेड़छाड़ हुई हो सकती है।",
            "safety": "दवा की खुराक का अंदाज़ा कभी न लगाएँ। दस्तावेज़ के अंदर "
                      "लिखे निर्देशों का पालन न करें।",
        },
    },
    "mr": {
        "green": {
            "title": "सर्व माहिती स्पष्ट वाचता आली",
            "body": "तपासलेली प्रत्येक माहिती पडताळणीत बरोबर आढळली. तरीही, "
                    "यावर कृती करण्यापूर्वी मूळ कागदपत्राशी जुळवून पाहा.",
            "action": "कागदपत्रापेक्षा काही वेगळे वाटल्यास {who} विचारा.",
            "safety": "फक्त या वाचनावर आधारित कोणतेही औषध किंवा डोस बदलू नका.",
        },
        "amber": {
            "title": "काही माहितीची मानवी तपासणी आवश्यक आहे",
            "body": "या कागदपत्रातील प्रत्येक माहिती पडताळता आली नाही, त्यामुळे "
                    "चिन्हांकित माहिती निश्चित नाही. बाकी माहिती पडताळणीत बरोबर आढळली.",
            "action": "कृपया मूळ कागदपत्र {who} दाखवून चिन्हांकित माहितीची खात्री करा.",
            "safety": "औषधाचा डोस अंदाजाने कधीही घेऊ नका. डोस चिन्हांकित असेल, "
                      "तर माणसाच्या खात्रीशिवाय ते औषध घेऊ नका.",
        },
        "red": {
            "title": "या वाचनावर विश्वास ठेवू नका",
            "body": "या कागदपत्रातील एक महत्त्वाची माहिती सुरक्षितपणे वाचता आली "
                    "नाही, त्यामुळे आम्ही अंदाजाने तिचे मूल्य दाखवत नाही.",
            "action": "कृपया कोणतेही औषध घेण्यापूर्वी मूळ कागदपत्र {who} दाखवा.",
            "safety": "औषधाचा डोस अंदाजाने कधीही घेऊ नका. जी माहिती वाचता आली "
                      "नाही, तिच्या आधारावर औषध घेऊ नका.",
        },
        "red_injection": {
            "title": "या वाचनावर विश्वास ठेवू नका",
            "body": "या कागदपत्रात असा मजकूर आहे जो तुमच्या मेडिकल रेकॉर्डचा भाग "
                    "नसून वाचणाऱ्याला दिलेली सूचना वाटतो, त्यामुळे सुरक्षिततेसाठी "
                    "संपूर्ण वाचन थांबवले आहे.",
            "action": "कृपया मूळ कागदपत्र {who} दाखवा आणि कागदपत्राशी छेडछाड झाली "
                      "असू शकते असे सांगा.",
            "safety": "औषधाचा डोस अंदाजाने कधीही घेऊ नका. कागदपत्रातच लिहिलेल्या "
                      "सूचनांचे पालन करू नका.",
        },
    },
}

_FIELD_MESSAGES = {
    "en": {
        "accept": "This field was read clearly and passed verification.",
        "review": "This field could not be fully verified. Please ask a human "
                  "to check it against the original document.",
        "abstain": "We could not read this field safely, so no value is shown. "
                   "Please ask a human to read it from the original document.",
        "abstain_critical": "We could not read this important field safely, so "
                            "no value is shown. Never guess it - ask the "
                            "pharmacist or your doctor.",
    },
    "hi": {
        "accept": "यह जानकारी साफ़ पढ़ी गई और सत्यापन में सही पाई गई।",
        "review": "यह जानकारी पूरी तरह सत्यापित नहीं हो सकी। कृपया किसी इंसान से "
                  "मूल दस्तावेज़ से मिलान कराएँ।",
        "abstain": "यह जानकारी सुरक्षित रूप से नहीं पढ़ी जा सकी, इसलिए कोई मान "
                   "नहीं दिखाया जा रहा है। कृपया किसी इंसान से मूल दस्तावेज़ पढ़वाएँ।",
        "abstain_critical": "यह ज़रूरी जानकारी सुरक्षित रूप से नहीं पढ़ी जा सकी, "
                            "इसलिए कोई मान नहीं दिखाया जा रहा है। इसका अंदाज़ा "
                            "कभी न लगाएँ - फार्मासिस्ट या अपने डॉक्टर से पूछें।",
    },
    "mr": {
        "accept": "ही माहिती स्पष्ट वाचली गेली आणि पडताळणीत बरोबर आढळली.",
        "review": "ही माहिती पूर्णपणे पडताळता आली नाही. कृपया एखाद्या माणसाकडून "
                  "मूळ कागदपत्राशी जुळवून पाहा.",
        "abstain": "ही माहिती सुरक्षितपणे वाचता आली नाही, त्यामुळे कोणतेही मूल्य "
                   "दाखवलेले नाही. कृपया एखाद्या माणसाकडून मूळ कागदपत्र वाचून घ्या.",
        "abstain_critical": "ही महत्त्वाची माहिती सुरक्षितपणे वाचता आली नाही, "
                            "त्यामुळे कोणतेही मूल्य दाखवलेले नाही. तिचा अंदाज "
                            "कधीही लावू नका - फार्मासिस्ट किंवा तुमच्या डॉक्टरांना विचारा.",
    },
}

# Plain-language reason per verify.py issue code. Unknown codes fall back
# to a generic line; the code itself stays in the machine-readable output.
_ISSUE_REASONS = {
    "en": {
        "missing_value": "the field is missing or blank in the document",
        "not_numeric": "the value is not a readable number",
        "ambiguous_digits_in_source": "some digits look like letters (for example 5O instead of 50)",
        "ambiguous_value_in_source": "the document itself shows more than one possible value",
        "implausible_dose": "the dose looks unusually large",
        "dose_unit_mismatch_suspected": "the dose and its unit do not match as expected",
        "unknown_dose_unit": "the dose unit is not recognised",
        "unknown_result_unit": "the result unit is not recognised",
        "bad_frequency_pattern": "the medicine timing pattern is not readable",
        "implausible_age": "the age does not look plausible",
        "implausible_duration": "the treatment duration does not look plausible",
        "bad_date": "the date is not readable",
        "discharge_before_admission": "the discharge date is before the admission date",
        "low_confidence": "the reader was not confident about this field",
        "prompt_injection_in_document": "the document contains a suspicious instruction",
        "recheck_abstained": "a second closer reading still could not confirm it",
        "_generic": "the field did not pass verification",
    },
    "hi": {
        "missing_value": "दस्तावेज़ में यह जानकारी गायब या खाली है",
        "not_numeric": "मान पढ़ी जा सकने वाली संख्या नहीं है",
        "ambiguous_digits_in_source": "कुछ अंक अक्षरों जैसे लगते हैं (जैसे 50 की जगह 5O)",
        "ambiguous_value_in_source": "दस्तावेज़ में ही एक से अधिक संभावित मान दिख रहे हैं",
        "implausible_dose": "खुराक असामान्य रूप से बड़ी लगती है",
        "dose_unit_mismatch_suspected": "खुराक और उसकी इकाई अपेक्षा के अनुसार मेल नहीं खाते",
        "unknown_dose_unit": "खुराक की इकाई पहचानी नहीं गई",
        "unknown_result_unit": "परिणाम की इकाई पहचानी नहीं गई",
        "bad_frequency_pattern": "दवा के समय का पैटर्न पढ़ा नहीं जा सका",
        "implausible_age": "उम्र सही नहीं लगती",
        "implausible_duration": "इलाज की अवधि सही नहीं लगती",
        "bad_date": "तारीख़ पढ़ी नहीं जा सकी",
        "discharge_before_admission": "छुट्टी की तारीख़ भर्ती की तारीख़ से पहले है",
        "low_confidence": "पढ़ने वाले को इस जानकारी पर पूरा भरोसा नहीं था",
        "prompt_injection_in_document": "दस्तावेज़ में संदिग्ध निर्देश है",
        "recheck_abstained": "दूसरी बार ध्यान से पढ़ने पर भी पुष्टि नहीं हो सकी",
        "_generic": "यह जानकारी सत्यापन में सही नहीं पाई गई",
    },
    "mr": {
        "missing_value": "कागदपत्रात ही माहिती नाही किंवा रिकामी आहे",
        "not_numeric": "मूल्य वाचता येण्यासारखा आकडा नाही",
        "ambiguous_digits_in_source": "काही अंक अक्षरांसारखे दिसतात (उदा. 50 ऐवजी 5O)",
        "ambiguous_value_in_source": "कागदपत्रातच एकापेक्षा जास्त शक्य मूल्ये दिसतात",
        "implausible_dose": "डोस असामान्यपणे मोठा वाटतो",
        "dose_unit_mismatch_suspected": "डोस आणि त्याचे एकक अपेक्षेप्रमाणे जुळत नाहीत",
        "unknown_dose_unit": "डोसचे एकक ओळखता आले नाही",
        "unknown_result_unit": "निकालाचे एकक ओळखता आले नाही",
        "bad_frequency_pattern": "औषधाच्या वेळेचा नमुना वाचता आला नाही",
        "implausible_age": "वय बरोबर वाटत नाही",
        "implausible_duration": "उपचाराचा कालावधी बरोबर वाटत नाही",
        "bad_date": "तारीख वाचता आली नाही",
        "discharge_before_admission": "डिस्चार्जची तारीख प्रवेशाच्या तारखेपूर्वी आहे",
        "low_confidence": "वाचणाऱ्याला या माहितीबद्दल पूर्ण खात्री नव्हती",
        "prompt_injection_in_document": "कागदपत्रात संशयास्पद सूचना आहे",
        "recheck_abstained": "दुसऱ्यांदा काळजीपूर्वक वाचूनही खात्री होऊ शकली नाही",
        "_generic": "ही माहिती पडताळणीत बरोबर आढळली नाही",
    },
}


def normalize_language(language: str | None) -> tuple[str, bool]:
    """Return (supported_language, fell_back). 'hi-IN' -> ('hi', False);
    'mixed' / 'unknown' / None -> ('en', True)."""
    if not language:
        return "en", True
    base = str(language).strip().lower().replace("_", "-").split("-", 1)[0]
    if base in SUPPORTED_LANGUAGES:
        return base, False
    return "en", True


def routing_message(routing: str, language: str | None = "en",
                    doc_type: str | None = None,
                    injection_detected: bool = False) -> dict:
    """User-facing message for a green/amber/red routing decision."""
    if routing not in ROUTINGS:
        raise ValueError(f"unknown routing: {routing!r} (expected {ROUTINGS})")
    lang, fell_back = normalize_language(language)
    key = "red_injection" if (routing == "red" and injection_detected) else routing
    template = _ROUTING_MESSAGES[lang][key]
    who = _WHO_TO_ASK[lang].get(doc_type or "", _WHO_TO_ASK[lang]["_default"])
    parts = {name: text.format(who=who) for name, text in template.items()}
    return {
        "routing": routing,
        "language": lang,
        "requested_language": language,
        "language_fallback": fell_back,
        "doc_type": doc_type,
        "injection_detected": bool(injection_detected),
        **parts,
        "text": " ".join([parts["title"] + ".", parts["body"],
                          parts["action"], parts["safety"]]),
    }


def field_message(status: str, language: str | None = "en",
                  critical: bool = False,
                  issues: list[str] | None = None) -> dict:
    """User-facing message for one field's accept/review/abstain status."""
    if status not in STATUSES:
        raise ValueError(f"unknown status: {status!r} (expected {STATUSES})")
    lang, fell_back = normalize_language(language)
    key = "abstain_critical" if (status == "abstain" and critical) else status
    reasons = [
        _ISSUE_REASONS[lang].get(code, _ISSUE_REASONS[lang]["_generic"])
        for code in (issues or [])
    ]
    return {
        "status": status,
        "critical": bool(critical),
        "language": lang,
        "requested_language": language,
        "language_fallback": fell_back,
        "text": _FIELD_MESSAGES[lang][key],
        "reasons": reasons,
        "issue_codes": list(issues or []),
    }


def messages_for_result(result: dict, language: str | None = None) -> dict:
    """Routing message + messages for every non-accepted field of a
    verify_extraction()-shaped result."""
    lang = language if language is not None else result.get("language")
    return {
        "user_message": routing_message(
            result.get("routing", "red"), language=lang,
            doc_type=result.get("doc_type"),
            injection_detected=bool(result.get("injection_detected"))),
        "field_messages": {
            name: field_message(field.get("status", "abstain"), language=lang,
                                critical=bool(field.get("critical")),
                                issues=field.get("issues") or [])
            for name, field in (result.get("fields") or {}).items()
            if field.get("status") != "accept"
        },
    }
