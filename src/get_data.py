import requests
import json
import os

from .logger import Logger

apis = {
    "archives": "https://www.cbn.gov.ng/api/GetArchives?format=json",
    "money_laundering": "https://www.cbn.gov.ng/api/GetAMLCFTGuidelines?format=json",
    "circulars": "https://www.cbn.gov.ng/api/GetAllCirculars?format=json",
    "publications": "https://www.cbn.gov.ng/api/GetAllPublications?format=json",
    "all_docs": "https://www.cbn.gov.ng/api/GetAllDocuments?format=json",
}

logger = Logger()

# Cache directory
CACHE_DIR = "src/data"


def get_data(api_url="money_laundering", force_refresh=False):
    """
    Retrieves data from the CBN API with local file caching.
    
    Args:
        api_url: Which API to fetch from (default: "money_laundering")
        force_refresh: If True, bypass cache and fetch fresh data
    
    Returns:
        List of records from the API
    """
    component_name = "GET DATA"
    
    # Ensure cache directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    cache_file = os.path.join(CACHE_DIR, f"{api_url}.json")
    
    # Check if cache exists and we're not forcing a refresh
    if os.path.exists(cache_file) and not force_refresh:
        logger.log(component_name, f"Loading data from cache: {cache_file}")
        with open(cache_file, "r") as file:
            data = json.load(file)
            logger.log(component_name, f"Loaded {len(data)} records from cache")
            return data
    
    # Fetch from API
    logger.log(component_name, f"Fetching data from API: {api_url}")
    response = requests.get(apis[api_url])
    
    if response.status_code == 200:
        data = response.json()
        
        # Save to cache
        with open(cache_file, "w") as file:
            json.dump(data, file, indent=2)
        
        logger.log(component_name, f"Successfully retrieved and cached {len(data)} records")
        return data
    else:
        logger.err(component_name, f"Error fetching data: HTTP {response.status_code}")
        return None
