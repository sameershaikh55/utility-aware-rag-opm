# EU AI Act & GDPR Compliance Reference Summary

> **Official References:** Regulation (EU) 2024/1689 (Artificial Intelligence Act / EU AI Act) and Regulation (EU) 2016/679 (General Data Protection Regulation / GDPR). This document is a curated factual summary for RAG evaluation and does not constitute legal advice.

## 1. EU AI Act Risk Tiers & Prohibited Practices
The EU AI Act (Regulation (EU) 2024/1689) classifies artificial intelligence systems into four risk tiers: Unacceptable Risk (prohibited), High-Risk (strictly regulated), Limited-Risk (subject to transparency obligations), and Minimal-Risk (unregulated, with voluntary codes of conduct). Under Article 5, the following unacceptable-risk AI practices are prohibited across the European Union:
* Social scoring of natural persons by public or private actors based on social behavior or personality characteristics that leads to detrimental or unfavorable treatment.
* Subliminal, purposefully manipulative, or deceptive techniques that materially distort behavior and are reasonably likely to cause significant harm.
* Exploitation of vulnerabilities due to age, disability, or specific social or economic situations to materially distort behavior causing significant harm.
* Untargeted scraping of facial images from the internet or CCTV footage to create or expand facial recognition databases.
* Emotion recognition systems in workplaces and educational institutions, except where deployed for medical or safety reasons.
* Biometric categorization systems inferring sensitive attributes such as race, political opinions, trade union membership, religious or philosophical beliefs, sex life, or sexual orientation.
* Predictive policing assessments of natural persons' risk of committing a criminal offense based solely on profiling or personality traits.
* Real-time remote biometric identification (RBI) in publicly accessible spaces for law enforcement, subject only to narrow, strictly authorized exceptions (such as searching for missing or abducted persons, preventing an imminent terrorist threat, or locating suspects of specified serious crimes).

## 2. High-Risk AI Systems & Compliance Obligations
Under Article 6 of the EU AI Act, an AI system is classified as High-Risk via two pathways: (1) AI systems used as safety components of products (or products themselves) governed by EU harmonization legislation listed in Annex I (including medical devices, machinery, toys, aviation, and motor vehicles), or (2) standalone AI systems listed in Annex III across eight critical domains: biometrics, critical infrastructure, education and vocational training, employment and worker management, access to essential private and public services (such as creditworthiness evaluation and emergency dispatch), law enforcement, migration and border control, and administration of justice and democratic processes.
* Provider Obligations (Articles 9–15): Providers of high-risk AI systems must implement a continuous lifecycle risk management system, apply data governance and quality standards to training, validation, and testing datasets, maintain technical documentation, enable automatic event logging (record-keeping), provide clear instructions for use, design effective human oversight measures, and meet accuracy, robustness, and cybersecurity standards.
* Deployer Obligations (Articles 26–27): Deployers must use high-risk systems in accordance with instructions for use, assign competent natural persons for human oversight, monitor system operation, retain automatically generated logs for at least 6 months (unless EU or national law requires otherwise), and conduct a Fundamental Rights Impact Assessment (FRIA) prior to deploying specified high-risk systems (required for public bodies, entities providing public services, and private entities evaluating creditworthiness or life and health insurance risk).

## 3. Limited-Risk Transparency & General-Purpose AI (GPAI) Models
Under Article 50 of the EU AI Act, Limited-Risk AI systems are subject to targeted transparency duties:
* Providers of AI systems intended to interact directly with natural persons (such as chatbots) must design them so users are informed they are interacting with an AI system.
* Providers generating synthetic audio, image, video, or text content must ensure outputs are marked in a machine-readable format and detectable as artificially generated or manipulated.
* Deployers of emotion recognition or biometric categorization systems must inform exposed natural persons of the system's operation, and deployers of deepfakes (or AI-generated text published to inform the public on matters of public interest without human editorial review) must disclose that the content has been artificially generated or manipulated.
* General-Purpose AI (GPAI) Models (Chapter V): All GPAI model providers must maintain up-to-date technical documentation, supply information to downstream providers, implement a copyright compliance policy, and publish a sufficiently detailed summary of training data. GPAI models presenting **systemic risk**—presumed when cumulative training compute exceeds 10^25 floating-point operations (FLOPs)—must also perform model evaluations and adversarial testing (red-teaming), assess and mitigate systemic risks, report serious incidents to the EU AI Office, and ensure adequate cybersecurity protection.

## 4. EU AI Act Phased Application Timeline
Regulation (EU) 2024/1689 was published in the Official Journal of the European Union on July 12, 2024 and entered into force 20 days later on August 1, 2024. Its provisions apply on a phased schedule:
* 6 months (February 2, 2025): Prohibitions on unacceptable-risk AI practices (Article 5) and AI literacy obligations (Article 4) take effect.
* 12 months (August 2, 2025): Governance rules (including the EU AI Office, AI Board, and national competent authorities), General-Purpose AI (GPAI) model obligations, and penalty frameworks apply (fines specifically for GPAI providers take effect 12 months later on August 2, 2026).
* 24 months (August 2, 2026): Full general application of the EU AI Act, including compliance obligations for Annex III high-risk AI systems, Article 50 transparency rules, and national AI regulatory sandboxes.
* 36 months (August 2, 2027): Extended transition deadline for high-risk AI systems embedded as safety components in regulated products listed under Annex I (such as medical devices, machinery, and vehicles).

## 5. EU AI Act Administrative Fine Tiers
Article 99 and Article 101 of the EU AI Act establish a tiered administrative fine structure calculated against total worldwide annual turnover of the preceding financial year:
* Tier 1 (Non-compliance with Prohibited AI practices under Article 5): Administrative fines up to EUR 35 million or 7% of total worldwide annual turnover, whichever is higher.
* Tier 2 (Non-compliance with most other obligations, including High-Risk AI requirements, Article 50 transparency rules, and notified body obligations): Administrative fines up to EUR 15 million or 3% of total worldwide annual turnover, whichever is higher.
* Tier 3 (Supplying incorrect, incomplete, or misleading information to notified bodies or national competent authorities): Administrative fines up to EUR 7.5 million or 1% of total worldwide annual turnover, whichever is higher.
* GPAI Model Provider Fines (Article 101): The European Commission may impose fines on GPAI providers up to EUR 15 million or 3% of total worldwide annual turnover, whichever is higher.
* SME and Startup Proportionality Rule: For small and medium-sized enterprises (SMEs), including startups, each fine cap is calculated as whichever of the fixed EUR amount or the turnover percentage is lower, rather than higher.

## 6. GDPR Legal Bases & Core Processing Principles
The General Data Protection Regulation (Regulation (EU) 2016/679, GDPR) became enforceable on May 25, 2018 and governs the processing of personal data across the European Economic Area. Under Article 6(1), personal data processing is lawful only if at least one of six legal bases applies:
* Consent: The data subject has given freely given, specific, informed, and unambiguous consent for one or more specific purposes.
* Contract: Processing is necessary for the performance of a contract with the data subject or pre-contractual steps requested by the data subject.
* Legal Obligation: Processing is necessary for compliance with a legal obligation to which the controller is subject.
* Vital Interests: Processing is necessary to protect the vital interests of the data subject or another natural person.
* Public Interest: Processing is necessary for the performance of a task carried out in the public interest or in the exercise of official authority vested in the controller.
* Legitimate Interests: Processing is necessary for the legitimate interests pursued by the controller or a third party, except where overridden by the interests or fundamental rights and freedoms of the data subject (in particular where the data subject is a child).
Under Article 5, all personal data processing must adhere to seven core principles: lawfulness, fairness, and transparency; purpose limitation; data minimization; accuracy; storage limitation; integrity and confidentiality (security); and accountability.

## 7. GDPR Data Subject Rights & Response Deadlines
Chapters III (Articles 12–22) of the GDPR grant individuals enforceable rights over their personal data:
* Right of Access (Article 15): Data subjects may obtain confirmation of whether their personal data is being processed and receive a copy of the data along with processing details.
* Right to Rectification (Article 16) and Right to Erasure / "Right to be Forgotten" (Article 17): Data subjects may demand correction of inaccurate data or deletion of personal data when statutory grounds apply (such as withdrawal of consent or when data is no longer necessary for its original purpose).
* Right to Restriction of Processing (Article 18), Right to Data Portability (Article 20, receiving data in a structured, commonly used, machine-readable format), and Right to Object (Article 21, including an unconditional right to object to direct marketing).
* Automated Decision-Making and Profiling (Article 22): Data subjects have the right not to be subject to a decision based solely on automated processing, including profiling, that produces legal effects or similarly significant effects, unless necessary for a contract, authorized by EU or Member State law, or based on explicit consent.
* Response Deadline (Article 12(3)): Controllers must respond to data subject requests without undue delay and at the latest within 1 month of receipt. This deadline may be extended by 2 further months (up to 3 months total) where necessary due to the complexity and number of requests, provided the controller notifies the data subject of the extension and reasons within the initial 1-month period.

## 8. GDPR Breach Notification & Administrative Fines
Articles 33, 34, and 83 of the GDPR establish strict incident reporting timelines and a two-tier administrative fine framework:
* Supervisory Authority Breach Notification (Article 33): In the case of a personal data breach, the controller must notify the competent supervisory authority without undue delay and, where feasible, not later than 72 hours after having become aware of it, unless the breach is unlikely to result in a risk to the rights and freedoms of natural persons. If notification occurs after 72 hours, it must be accompanied by reasons for the delay.
* Data Subject Breach Notification (Article 34): When a personal data breach is likely to result in a high risk to the rights and freedoms of natural persons, the controller must communicate the breach to the affected data subjects without undue delay.
* Lower-Tier Administrative Fines (Article 83(4)): Infringements of controller and processor operational obligations (such as data protection impact assessments, records of processing activities, data protection officer duties, and breach notification rules) carry fines up to EUR 10 million or 2% of total worldwide annual turnover of the preceding financial year, whichever is higher.
* Upper-Tier Administrative Fines (Article 83(5)): Infringements of core provisions—including basic processing principles (Article 5), lawful bases and consent conditions (Articles 6–7), data subject rights (Articles 12–22), and unlawful international data transfers—carry fines up to EUR 20 million or 4% of total worldwide annual turnover of the preceding financial year, whichever is higher.
