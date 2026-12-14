from prompt_templates import build_campaign_prompt
from models import CampaignBrief, ExtractedProductInfo
from prompt_templates import build_extract_prompt, build_draft_prompt
from utils import validate_json_output
from conversation_manager import ConversationManager

def generate_campaign_brief(factsheet, max_retries=3):
    """Generate a validated campaign brief with automatic repair."""
    conversation = ConversationManager()

    # Use the template builder
    initial_prompt = build_campaign_prompt(factsheet)

    response = conversation.chat_completion(initial_prompt, temperature=0.2)

    print("Initial response:")
    print(response)
    print()

    success, result = validate_json_output(response, CampaignBrief)

    if success:
        return result

    # Repair loop (same as before)
    retries = 0
    while retries < max_retries:
        repair_prompt = f"""
The JSON had validation errors:

{result}

Please provide corrected JSON. Remember:
- campaign_goal must be "awareness", "engagement", or "conversion"
- All required fields must be present
- channel_recommendations must be a list of strings

Respond with valid JSON only.
"""
        response = conversation.chat_completion(repair_prompt, temperature=0.2)
        success, result = validate_json_output(response, CampaignBrief)

        if success:
            return result
        retries += 1

    raise ValueError(f"Could not generate valid brief after {max_retries} attempts")


def extract_product_info(factsheet, max_retries=3):
    """Extract structured information from product factsheet."""
    conversation = ConversationManager()

    prompt = build_extract_prompt(factsheet)
    response = conversation.chat_completion(prompt, temperature=0.2)
    success, result = validate_json_output(response, ExtractedProductInfo)

    if success:
        return result

    # Simple repair loop (same pattern as before)
    retries = 0
    while retries < max_retries:
        repair_prompt = f"The JSON had errors: {result}\n\nProvide corrected JSON matching the required structure."
        response = conversation.chat_completion(repair_prompt, temperature=0.2)
        success, result = validate_json_output(response, ExtractedProductInfo)
        if success:
            return result
        retries += 1

    raise ValueError(f"Could not extract product info after {max_retries} attempts")

def generate_campaign_brief_pipeline(factsheet, max_retries=3):
    """Generate campaign brief using multi-step pipeline."""

    # Step 1: Extract structured information
    print("Step 1: Extracting product information...")
    extracted = extract_product_info(factsheet, max_retries)
    print(f"✓ Extracted info for: {extracted.product_name}")

    # Step 2: Draft campaign brief
    print("Step 2: Drafting campaign brief...")
    conversation = ConversationManager()

    prompt = build_draft_prompt(extracted)
    response = conversation.chat_completion(prompt, temperature=0.2)
    success, result = validate_json_output(response, CampaignBrief)

    if success:
        print("✓ Valid campaign brief generated")
        return result

    # Step 3: Repair if needed
    print("Step 3: Repairing output...")
    retries = 0
    while retries < max_retries:
        repair_prompt = f"""
The JSON had validation errors:

{result}

Provide corrected JSON. Remember:
- campaign_goal must be "awareness", "engagement", or "conversion"
- All required fields must be present
- channel_recommendations must be a list of strings

Respond with JSON only. Keep each string value to 1–2 sentences max.
"""
        response = conversation.chat_completion(repair_prompt, temperature=0.2)
        success, result = validate_json_output(response, CampaignBrief)

        if success:
            print("✓ Repair successful")
            return result
        retries += 1

    raise ValueError(f"Could not generate valid brief after {max_retries} repair attempts")

if __name__ == "__main__":
    # factsheet = """
    # Product: Ethiopian Yirgacheffe Single-Origin Coffee
    # Origin: Yirgacheffe region, Ethiopia
    # Flavor Profile: Bright citrus notes, floral aroma, light body
    # Processing: Washed
    # Certifications: Fair Trade, Organic
    # Price Point: Premium ($18.99/bag)
    # """

    # campaign_brief = generate_campaign_brief(factsheet)
    # print(campaign_brief)

    factsheet = """
    Product: Limited Edition Geisha Reserve
    Origin: Hacienda La Esmeralda, Panama
    Altitude: 1,600-1,800 meters
    Processing: Natural, 72-hour fermentation
    Flavor Profile: Jasmine, bergamot, white peach, honey sweetness,
    silky body, complex finish with hints of tropical fruit
    Certifications: Single Estate, Competition Grade
    Limited Production: Only 500 bags produced this season
    Story: This micro-lot scored 94.1 points in the 2024 Cup of Excellence
    competition. The beans come from 30-year-old Geisha trees grown in
    volcanic soil. The extended fermentation process was developed
    specifically for this lot to enhance the floral characteristics.
    Price: $89.99/bag
    Previous Customer Feedback: "Best coffee I've ever tasted" - Coffee
    Review Magazine. Sold out in 3 days last year.
    """

    # product_info = extract_product_info(factsheet)
    # print(product_info.model_dump_json(indent=4))

    brief = generate_campaign_brief_pipeline(factsheet)
    print(f"\nCampaign: {brief.campaign_name}")
    print(f"Target: {brief.target_audience}")
    print(f"Message: {brief.key_message}")