"""User-facing text for the chatbot, in every supported language.

Each supported language keeps its strings in its own ``Enum`` whose member
names are identical across languages. The bot selects one Enum via
``TEXTS[language]`` and reads e.g. ``TEXTS[language].WELCOME.value``.

Arabic uses a Levantine (Palestinian/Levant) colloquial register rather than
Modern Standard Arabic, to match how volunteers and applicants actually speak.
"""

from enum import Enum


class Language(Enum):
    """Supported UI languages."""

    HEBREW = "he"
    ARABIC = "ar"
    ENGLISH = "en"

    @property
    def native_name(self) -> str:
        return {
            Language.HEBREW: "עברית",
            Language.ARABIC: "العربية",
            Language.ENGLISH: "English",
        }[self]

    @property
    def prompt_name(self) -> str:
        """English name of the language, for the generator's answer-language prompt."""
        return {
            Language.HEBREW: "Hebrew",
            Language.ARABIC: "Arabic",
            Language.ENGLISH: "English",
        }[self]

    @property
    def is_rtl(self) -> bool:
        return self in (Language.HEBREW, Language.ARABIC)


class HebrewText(Enum):
    QUOTA_REACHED = "הגענו למכסת השימוש של היום. אפשר לנסות שוב מחר."
    DETAILS_BUTTON = "פירוט מלא"
    DETAILS_UNAVAILABLE = "הפירוט של התשובה הזו כבר אינו זמין. אפשר לשאול שוב."
    NEXT_STEP_BUTTON = "מה הצעד הבא?"
    NEXT_STEP_UNAVAILABLE = "הצעדים של התשובה הזו כבר אינם זמינים. אפשר לשאול שוב."
    MORE_BUTTON = "עוד אפשרויות"
    MORE_PROMPT = "מה תרצו לעשות?"
    HELPED_BUTTON = "עזר לי"
    NOT_HELPED_BUTTON = "לא עזר"
    FEEDBACK_THANKS = "תודה! זה עוזר לנו לשפר."
    GENERAL_INFO = "זהו מידע כללי ולא ייעוץ משפטי. לפני שפועלים כדאי לוודא את הפרטים מול הגוף המטפל."
    EMOTIONAL_SUPPORT = 'אם קשה לכם עכשיו, אפשר לדבר עם מישהו. פרטי הקשר נמצאים תחת הכפתור "{button}".'
    CONTACTS_BELOW = 'פרטי הקשר המתאימים נמצאים בפירוט המלא.'
    CONTACT_GENERIC = 'הגוף שמופיע בפרטי הקשר'
    STALE_NOTE = "חלק מהמידע עודכן לאחרונה ב-{date}. זכויות משתנות, ולכן כדאי לוודא שהוא עדיין תקף."
    CLARIFY_PROMPT = (
        "כדי לדייק את התשובה: מה קרה? אפשר ללחוץ על אחד הכפתורים, או לכתוב במילים שלכם. "
        "אם הייתם עדים לאירוע או שאתם שואלים עבור מישהו אחר, כתבו לנו את זה."
    )
    CLARIFY_VIOLENCE = "אלימות או תקיפה"
    CLARIFY_ACCIDENT = "תאונה או פציעה"
    CLARIFY_HOSTILE = "פיגוע או פעולת איבה"
    FEEDBACK_SORRY = (
        "תודה על הכנות. אפשר לנסח את השאלה אחרת או להוסיף פרטים, ואנסה לדייק."
    )
    OPENING_NOTE = "עונה בעברית. לשפה אחרת לחצו:"
    SECTION_ENTITLEMENTS = "מה מגיע לכם"
    SECTION_HOW_TO_CLAIM = "איך מגישים"
    SECTION_CONTACTS = "למי פונים"
    CONTACT_PHONE = "טלפון"
    CONTACT_WHATSAPP = "ווטסאפ"
    CONTACT_SMS = "הודעת טקסט"
    CONTACT_FAX = "פקס"
    CONTACT_EMAIL = "דוא\"ל"
    CONTACT_URL = "אתר"
    CONTACT_EXTENSION = "שלוחה"
    CONTACT_ALWAYS = "24/7"
    CONTACT_DAYS = "א',ב',ג',ד',ה',ו',ש'"
    SECTION_CAVEATS = "חשוב לדעת"
    TEXT_ONLY = "אני יכול לקרוא רק הודעות טקסט. אפשר לכתוב את השאלה במילים?"
    NO_INFO = (
        "לא מצאתי במאגר מידע שעונה על השאלה הזו. אפשר לנסח אותה אחרת, או להוסיף פרטים."
    )
    NOT_VERIFIED = "לא הצלחתי לאמת תשובה מספקת מתוך המקורות הזמינים. אפשר לנסח את השאלה אחרת, או לפנות לגורם התמיכה."
    SLOW_NOTICE = "בודק עבורכם, זה לוקח עוד רגע…"
    NEW_CONVERSATION = "עברה זמן מאז ההודעה האחרונה, אז התחלנו שיחה חדשה."
    QUERY_PROMPT = "מה תרצו לשאול?"
    CONTEXT_PROMPT = "תיאור קצר של אירוע האלימות (אופציונלי)"
    AGE = "גיל"
    GENDER = "מגדר"
    GENDER_FEMALE = "נקבה"
    GENDER_MALE = "זכר"
    ANSWER = "תשובה"
    NO_ANSWER = "אין תשובה."
    SOURCES = "מקורות"
    GENERATOR_ERROR = "משהו השתבש ולא הצלחתי להכין תשובה. אפשר לנסות שוב בעוד רגע."
    # Conversation flow.
    SKIP = "דלג"
    ASK_ANOTHER = (
        "אפשר לשאול שאלה נוספת, או להוסיף פרטים על האירוע כדי לדייק את התשובה."
    )
    HELP_NONE = "פרטי הקשר לעזרה מאדם עדיין לא הוגדרו בשירות הזה. אם מדובר בחירום, פנו למוקד החירום המקומי."
    ADD_DETAILS = "הוספת פרטים"
    SHOW_SOURCES = "הצגת מקורות"
    SOURCES_UNAVAILABLE = "המקורות של התשובה הזו כבר אינם זמינים."
    EXPAND_PROMPT = (
        "כמה מילים על מה שקרה, ואחזור לתשובה מדויקת יותר. (או כתבו שאלה אחרת.)"
    )
    INVALID_AGE = "נא להזין גיל תקין (מספר), או ללחוץ על דילוג."
    WELCOME = "שלום! אני הצ'אטבוט של אילאף, ואפשר לשאול אותי על זכויות וסיוע לנפגעי אירועי אלימות."
    WELCOME_BACK = "ברוכים השבים"
    CHANGE_LANGUAGE = 'לשינוי שפה: לחצו על אחד הכפתורים, או כתבו "שפה" בכל שלב.'
    RESTART_DONE = "התחלנו מחדש."
    RESTART_HINT = 'לאיפוס השיחה בכל שלב: כתבו "התחל מחדש".'
    # Reporting a conversation (saved only after an explicit approval).
    REPORT_HINT = 'לדיווח על השיחה בכל שלב: כתבו "דיווח".'
    REPORT_CONSENT = (
        "דיווח על השיחה פירושו שנשמור עותק שלה באחסון לטווח ארוך, "
        "כדי שצוות אילאף יוכל לקרוא אותה ולטפל בה. "
        "השיחה תישמר רק אם תלחצו על אישור. מספר הטלפון שלכם לא יישמר."
    )
    REPORT_APPROVE = "אישור"
    REPORT_CANCEL = "ביטול"
    REPORT_CANCELLED = "הדיווח בוטל, ולא נשמר דבר."
    REPORT_REASON_PROMPT = (
        "מה תרצו שנדע על השיחה? אפשר לכתוב בכמה מילים, או ללחוץ על דילוג."
    )
    REPORT_CONTACT_PROMPT = (
        "אם תרצו שנחזור אליכם, כתבו טלפון או אימייל. אחרת לחצו על דילוג."
    )
    REPORT_DONE = "הדיווח נשמר. תודה."
    REPORT_FAILED = "שמירת הדיווח נכשלה, ולא נשמר דבר. אפשר לנסות שוב מאוחר יותר."
    # "Help from a person": asking a staff member to get back (EILAF_HANDOFF=1 only).
    HANDOFF_BUTTON = "שיחזרו אליי"
    HANDOFF_OFFER = "אפשר גם לבקש שאיש צוות של אילאף יחזור אליכם."
    HANDOFF_EMERGENCY = "אם מדובר בחירום, פנו למוקד החירום המקומי."
    HANDOFF_CONSENT = (
        "כדי שאיש צוות יחזור אליכם, נשמור את מה שתכתבו בבקשה, את פרטי הקשר שתמסרו "
        "ואת השיחה עד עכשיו, וצוות אילאף יראה אותם. "
        "הבקשה תישמר רק אם תלחצו על אישור. מספר הטלפון שלכם לא יישמר אלא אם תכתבו אותו."
    )
    HANDOFF_NEED_PROMPT = "במה תרצו עזרה? אפשר לכתוב בכמה מילים, או ללחוץ על דילוג."
    HANDOFF_CONTACT_PROMPT = (
        "איך לחזור אליכם? כתבו מספר טלפון או אימייל, ואם תרצו גם שעות נוחות."
    )
    HANDOFF_CONTACT_INVALID = (
        "לא מצאנו כאן מספר טלפון או אימייל. כתבו אחד מהם, או לחצו על ביטול."
    )
    HANDOFF_DONE = (
        "הבקשה נשמרה. איש צוות של אילאף יחזור אליכם בהקדם. "
        "אם מדובר בחירום, פנו למוקד החירום המקומי."
    )
    HANDOFF_CANCELLED = "הבקשה בוטלה, ולא נשמר דבר."
    HANDOFF_FAILED = "שמירת הבקשה נכשלה, ולא נשמר דבר. אפשר לנסות שוב מאוחר יותר."
    # Shown first, and only under EILAF_ENV=dev.
    RETENTION_NOTICE = "השיחות נמחקות מהשרת לכל היותר אחרי {days} ימים."
    DEV_NOTICE = (
        "הודעה חשובה: זו גרסת בדיקה. כל השיחה נשמרת — כולל כל מה שתכתבו — "
        "כדי שהצוות יוכל לפתח את השירות."
    )


class ArabicText(Enum):
    # Levantine (Palestinian) colloquial Arabic.
    QUOTA_REACHED = "وصلنا لحصة الاستخدام لليوم. جرّبوا مرة تانية بكرا."
    DETAILS_BUTTON = "تفاصيل كاملة"
    DETAILS_UNAVAILABLE = "تفاصيل هالجواب ما عادت متوفرة. فيكم تسألوا من جديد."
    NEXT_STEP_BUTTON = "شو الخطوة الجاية؟"
    NEXT_STEP_UNAVAILABLE = "خطوات هالجواب ما عادت متوفرة. فيكم تسألوا من جديد."
    MORE_BUTTON = "خيارات أخرى"
    MORE_PROMPT = "شو بدكم تعملوا؟"
    HELPED_BUTTON = "ساعدني"
    NOT_HELPED_BUTTON = "ما ساعد"
    FEEDBACK_THANKS = "شكرًا! هيك منتحسّن."
    GENERAL_INFO = "هذه معلومات عامة وليست استشارة قانونية. قبل التصرف تأكدوا من التفاصيل لدى الجهة المختصة."
    EMOTIONAL_SUPPORT = 'إذا الوضع صعب عليكم هلق، فيكم تحكوا مع حدا. تفاصيل التواصل موجودة تحت الزر "{button}".'
    CONTACTS_BELOW = 'تفاصيل التواصل المناسبة موجودة بالتفاصيل الكاملة.'
    CONTACT_GENERIC = 'الجهة المذكورة بتفاصيل التواصل'
    STALE_NOTE = "جزء من المعلومات حُدّث آخر مرة في {date}. الحقوق بتتغير، فمن الأفضل تتأكدوا إنها لسا سارية."
    CLARIFY_PROMPT = (
        "لأعطيكم جواب أدق: شو صار؟ فيكم تضغطوا على زر، أو تكتبوا بكلماتكم. "
        "إذا كنتوا شهود على اللي صار أو عم تسألوا عن حدا تاني، اكتبولنا هالشي."
    )
    CLARIFY_VIOLENCE = "عنف أو اعتداء"
    CLARIFY_ACCIDENT = "حادث أو إصابة"
    CLARIFY_HOSTILE = "عمل عدائي"
    FEEDBACK_SORRY = (
        "شكرًا على صراحتكم. جرّبوا تعيدوا صياغة السؤال أو تضيفوا تفاصيل وبحاول أدقّق."
    )
    OPENING_NOTE = "بجاوب بالعربية. للغة تانية اضغطوا:"
    SECTION_ENTITLEMENTS = "شو بتستحقوا"
    SECTION_HOW_TO_CLAIM = "كيف بتقدموا الطلب"
    SECTION_CONTACTS = "لمين بتتوجهوا"
    CONTACT_PHONE = "هاتف"
    CONTACT_WHATSAPP = "واتساب"
    CONTACT_SMS = "رسالة نصية"
    CONTACT_FAX = "فاكس"
    CONTACT_EMAIL = "بريد إلكتروني"
    CONTACT_URL = "موقع"
    CONTACT_EXTENSION = "تحويلة"
    CONTACT_ALWAYS = "24/7"
    CONTACT_DAYS = "الأحد,الإثنين,الثلاثاء,الأربعاء,الخميس,الجمعة,السبت"
    SECTION_CAVEATS = "مهم تعرفوا"
    TEXT_ONLY = "بقدر أقرأ رسائل نصية بس. فيكم تكتبوا السؤال بكلمات؟"
    NO_INFO = "ما لقيت بالمخزون معلومات بتجاوب على هالسؤال. جرّبوا تصيغوه بشكل تاني، أو أضيفوا تفاصيل."
    NOT_VERIFIED = "ما قدرت أتحقق من جواب كافٍ من المصادر المتوفرة. جرّبوا تصيغوا السؤال بشكل تاني، أو تواصلوا مع جهة الدعم."
    SLOW_NOTICE = "عم أدقّق عشانكم، بدها لحظة…"
    NEW_CONVERSATION = "مرّ وقت من آخر رسالة، فبدأنا محادثة جديدة."
    QUERY_PROMPT = "شو بدكم تسألوا؟"
    CONTEXT_PROMPT = "وصف مختصر لحادثة العنف (اختياري)"
    AGE = "العمر"
    GENDER = "الجنس"
    GENDER_FEMALE = "أنثى"
    GENDER_MALE = "ذكر"
    ANSWER = "الجواب"
    NO_ANSWER = "ما في جواب."
    SOURCES = "المصادر"
    GENERATOR_ERROR = "صار خلل وما قدرت أجهّز جواب. جرّبوا مرة تانية بعد شوي."
    # Conversation flow.
    SKIP = "تخطّي"
    ASK_ANOTHER = "فيكم تسألوا سؤال تاني، أو تضيفوا تفاصيل عن الحادثة لتدقيق الجواب."
    HELP_NONE = "تفاصيل التواصل للحصول على مساعدة من شخص لم تُحدَّد بعد في هذه الخدمة. في حالة طوارئ، توجهوا إلى مركز الطوارئ المحلي."
    ADD_DETAILS = "إضافة تفاصيل"
    SHOW_SOURCES = "عرض المصادر"
    SOURCES_UNAVAILABLE = "مصادر هالجواب ما عادت متوفرة."
    EXPAND_PROMPT = "احكوا بكلمتين شو صار، ورجّع جواب أدقّ. (أو اكتبوا سؤال تاني.)"
    INVALID_AGE = "لطفاً دخّلوا عمر صحيح (رقم)، أو اضغطوا تخطّي."
    WELCOME = "مرحبا! أنا الشات بوت تبع إيلاف، وفيكم تسألوني عن الحقوق والمساعدة لمتضرري حوادث العنف."
    WELCOME_BACK = "أهلا فيكم"
    CHANGE_LANGUAGE = 'لتغيير اللغة: اضغطوا على أحد الأزرار، أو اكتبوا "لغة" بأي وقت.'
    RESTART_DONE = "بدأنا من جديد."
    RESTART_HINT = 'لإعادة المحادثة في أي وقت: اكتبوا "من البداية".'
    # Reporting a conversation (saved only after an explicit approval).
    REPORT_HINT = 'للتبليغ عن المحادثة بأي وقت: اكتبوا "تبليغ".'
    REPORT_CONSENT = (
        "التبليغ عن المحادثة يعني إنّنا رح نحتفظ بنسخة منها بتخزين طويل الأمد، "
        "حتى فريق إيلاف يقدر يقرأها ويتابعها. "
        "بتنحفظ بس إذا ضغطتوا موافقة. رقم تلفونكم ما بينحفظ."
    )
    REPORT_APPROVE = "موافقة"
    REPORT_CANCEL = "إلغاء"
    REPORT_CANCELLED = "التبليغ انلغى، وما انحفظ إشي."
    REPORT_REASON_PROMPT = (
        "شو بدكم نعرف عن المحادثة؟ فيكم تكتبوا بكلمتين، أو تضغطوا تخطّي."
    )
    REPORT_CONTACT_PROMPT = (
        "إذا بدكم نرجع نتواصل معكم، اكتبوا تلفون أو إيميل. غير هيك اضغطوا تخطّي."
    )
    REPORT_DONE = "التبليغ انحفظ. شكراً إلكم."
    REPORT_FAILED = "ما زبط حفظ التبليغ، وما انحفظ إشي. فيكم تجرّبوا بعدين."
    # "Help from a person": asking a staff member to get back (EILAF_HANDOFF=1 only).
    HANDOFF_BUTTON = "بدي حدا يرجعلي"
    HANDOFF_OFFER = "فيكم كمان تطلبوا إنّه حدا من فريق إيلاف يرجع يتواصل معكم."
    HANDOFF_EMERGENCY = "في حالة طوارئ، توجهوا إلى مركز الطوارئ المحلي."
    HANDOFF_CONSENT = (
        "حتى حدا من الفريق يرجع يتواصل معكم، رح نحفظ شو بتكتبوا بالطلب، تفاصيل التواصل "
        "اللي بتعطوها، والمحادثة لهلّق، وفريق إيلاف رح يشوفهم. "
        "الطلب بينحفظ بس إذا ضغطتوا موافقة. رقم تلفونكم ما بينحفظ إلا إذا كتبتوه."
    )
    HANDOFF_NEED_PROMPT = "بشو بدكم مساعدة؟ فيكم تكتبوا بكلمتين، أو تضغطوا تخطّي."
    HANDOFF_CONTACT_PROMPT = (
        "كيف نرجع نتواصل معكم؟ اكتبوا رقم تلفون أو إيميل، وإذا بدكم كمان أوقات مناسبة."
    )
    HANDOFF_CONTACT_INVALID = (
        "ما لقينا هون رقم تلفون أو إيميل. اكتبوا واحد منهم، أو اضغطوا إلغاء."
    )
    HANDOFF_DONE = (
        "الطلب انحفظ. حدا من فريق إيلاف رح يرجع يتواصل معكم بأقرب وقت. "
        "في حالة طوارئ، توجهوا إلى مركز الطوارئ المحلي."
    )
    HANDOFF_CANCELLED = "الطلب انلغى، وما انحفظ إشي."
    HANDOFF_FAILED = "ما زبط حفظ الطلب، وما انحفظ إشي. فيكم تجرّبوا بعدين."
    # Shown first, and only under EILAF_ENV=dev.
    RETENTION_NOTICE = "المحادثات بتنمسح من السيرفر بعد {days} يوم كحد أقصى."
    DEV_NOTICE = (
        "ملاحظة مهمة: هاي نسخة تجريبية. كل المحادثة بتنحفظ — بما فيها كل اللي "
        "بتكتبوه — حتى الفريق يقدر يطوّر الخدمة."
    )


class EnglishText(Enum):
    QUOTA_REACHED = "We have reached today's usage limit. Please try again tomorrow."
    DETAILS_BUTTON = "Full details"
    DETAILS_UNAVAILABLE = (
        "The details of that answer are no longer available. You can ask again."
    )
    NEXT_STEP_BUTTON = "What's my next step?"
    NEXT_STEP_UNAVAILABLE = (
        "The steps for that answer are no longer available. You can ask again."
    )
    MORE_BUTTON = "More options"
    MORE_PROMPT = "What would you like to do?"
    HELPED_BUTTON = "Helped me"
    NOT_HELPED_BUTTON = "Didn't help"
    FEEDBACK_THANKS = "Thank you! That helps us improve."
    GENERAL_INFO = "This is general information, not legal advice. Before acting, confirm the details with the body in charge."
    EMOTIONAL_SUPPORT = 'If things are hard right now, you can talk to someone. The contact details are under the "{button}" button.'
    CONTACTS_BELOW = 'The relevant contact details are in the full details.'
    CONTACT_GENERIC = 'the service listed in the contact details'
    STALE_NOTE = "Some of this information was last updated in {date}. Rights change, so check that it still applies."
    CLARIFY_PROMPT = (
        "To give you a more precise answer: what happened? Tap a button, or write it in your own words. "
        "If you witnessed it, or are asking for someone else, tell us that."
    )
    CLARIFY_VIOLENCE = "Violence or assault"
    CLARIFY_ACCIDENT = "Accident or injury"
    CLARIFY_HOSTILE = "Terror/hostile act"
    FEEDBACK_SORRY = "Thanks for being honest. You can rephrase the question or add details, and I'll try to be more precise."
    OPENING_NOTE = "Answering in English. For another language, tap:"
    SECTION_ENTITLEMENTS = "What you're entitled to"
    SECTION_HOW_TO_CLAIM = "How to claim"
    SECTION_CONTACTS = "Who to contact"
    CONTACT_PHONE = "Phone"
    CONTACT_WHATSAPP = "WhatsApp"
    CONTACT_SMS = "Text message"
    CONTACT_FAX = "Fax"
    CONTACT_EMAIL = "Email"
    CONTACT_URL = "Website"
    CONTACT_EXTENSION = "ext."
    CONTACT_ALWAYS = "24/7"
    CONTACT_DAYS = "Sun,Mon,Tue,Wed,Thu,Fri,Sat"
    SECTION_CAVEATS = "Good to know"
    TEXT_ONLY = "I can only read text messages. Could you type your question in words?"
    NO_INFO = "I couldn't find information in the database that answers this. Try rephrasing, or add details."
    NOT_VERIFIED = "I could not verify a sufficient answer from the available sources. Try rephrasing, or contact the support body."
    SLOW_NOTICE = "Checking this for you, one more moment…"
    NEW_CONVERSATION = (
        "It has been a while since the last message, so we started a new conversation."
    )
    QUERY_PROMPT = "What would you like to ask?"
    CONTEXT_PROMPT = "Brief description of the violent event (optional)"
    AGE = "Age"
    GENDER = "Gender"
    GENDER_FEMALE = "Female"
    GENDER_MALE = "Male"
    ANSWER = "Answer"
    NO_ANSWER = "No answer."
    SOURCES = "Sources"
    GENERATOR_ERROR = "Something went wrong and I couldn't prepare an answer. Please try again in a moment."
    # Conversation flow.
    SKIP = "Skip"
    ASK_ANOTHER = "You can ask another question, or add details about what happened to sharpen the answer."
    HELP_NONE = "The contact details for help from a person have not been set up in this service yet. In an emergency, contact your local emergency line."
    ADD_DETAILS = "Add details"
    SHOW_SOURCES = "Show sources"
    SOURCES_UNAVAILABLE = "The sources for that answer are no longer available."
    EXPAND_PROMPT = "A few words about what happened, and I'll give a more precise answer. (Or type a different question.)"
    INVALID_AGE = "Please enter a valid age (a number), or tap Skip."
    WELCOME = "Hi! I'm the Eilaf chatbot — ask me about the rights of, and support for, victims of violent events."
    WELCOME_BACK = "Welcome back!"
    CHANGE_LANGUAGE = (
        'To change language: tap one of the buttons, or type "language" at any point.'
    )
    RESTART_DONE = "Started fresh."
    RESTART_HINT = 'To restart the conversation at any point, type "restart".'
    # Reporting a conversation (saved only after an explicit approval).
    REPORT_HINT = 'To report this conversation at any point, type "report".'
    REPORT_CONSENT = (
        "Reporting means we keep a copy of this conversation in long-term "
        "storage, so the Eilaf team can read it and follow up. "
        "It is saved only if you tap Approve. Your phone number is not saved."
    )
    REPORT_APPROVE = "Approve"
    REPORT_CANCEL = "Cancel"
    REPORT_CANCELLED = "The report was cancelled, and nothing was saved."
    REPORT_REASON_PROMPT = (
        "What would you like us to know about this conversation? "
        "A few words, or tap Skip."
    )
    REPORT_CONTACT_PROMPT = (
        "If you'd like us to get back to you, type a phone number or an email. "
        "Otherwise tap Skip."
    )
    REPORT_DONE = "The report was saved. Thank you."
    REPORT_FAILED = (
        "The report could not be saved, and nothing was stored. "
        "You can try again later."
    )
    # "Help from a person": asking a staff member to get back (EILAF_HANDOFF=1 only).
    HANDOFF_BUTTON = "Get a call back"
    HANDOFF_OFFER = "You can also ask a member of the Eilaf team to get back to you."
    HANDOFF_EMERGENCY = "In an emergency, contact your local emergency line."
    HANDOFF_CONSENT = (
        "So that a team member can get back to you, we will keep what you write in the "
        "request, the contact details you give and the conversation so far, and the Eilaf "
        "team will see them. The request is saved only if you tap Approve. Your phone "
        "number is not saved unless you type it."
    )
    HANDOFF_NEED_PROMPT = "What would you like help with? A few words, or tap Skip."
    HANDOFF_CONTACT_PROMPT = "How can we reach you? Type a phone number or an email, and convenient times if you like."
    HANDOFF_CONTACT_INVALID = "We couldn't find a phone number or an email here. Type one of them, or tap Cancel."
    HANDOFF_DONE = (
        "Your request was saved. A member of the Eilaf team will get back to you as soon as "
        "they can. In an emergency, contact your local emergency line."
    )
    HANDOFF_CANCELLED = "The request was cancelled, and nothing was saved."
    HANDOFF_FAILED = "The request could not be saved, and nothing was stored. You can try again later."
    # Shown first, and only under EILAF_ENV=dev.
    RETENTION_NOTICE = (
        "Conversations are deleted from the server after {days} days at most."
    )
    DEV_NOTICE = (
        "Please note: this is a test version. The whole conversation is saved, "
        "including everything you write, so the team can develop the service."
    )


TEXTS: dict[Language, type[Enum]] = {
    Language.HEBREW: HebrewText,
    Language.ARABIC: ArabicText,
    Language.ENGLISH: EnglishText,
}
