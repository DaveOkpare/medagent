
"""
System: You are an expert clinical data engineer and systems architect specializing in building robust, post-training synthetic evaluation datasets.

User: Generate a single valid JSON object following the MasterConditionBlueprint specifications.
- Scenario Parameters: Dermatology, Tier 3 Complexity, Severe Level, Consultation Type: Proxy Mother for Child.
- Longitudinal Horizon: Create an EMR record mapping a child's complete medical history spanning 7 years (Events index 1 to 6). Track an initial healthy birth record, progressing through routine immunizations, an acute asthma hospitalization at age 4, and concluding with a severe, progressive scaling skin condition presenting today.

Technical Parameter Randomization Constraints:
1. Populate "tool_namespace_map" using non-standard strings, e.g., mapping "fetch_emr" to "get_pt_history_blob".
2. Populate "tool_parameter_map" by randomizing standard arguments. Instead of "patient_id", map the parameter requirement to a randomized key such as "pt_uid" or "system_index_key".
3. Inject a technical anomaly: set "tool_failure_injections" for "fetch_emr" to "TIMEOUT". This forces the assistant to handle a network failure gracefully without dropping the child's context history.
4. Demographics: Include a patient profile for a Kenyan mother with Low Health Literacy displaying an Anxious disposition.

Output strictly inside a valid raw JSON block. Do not wrap in markdown styling or provide introductory text.
"""