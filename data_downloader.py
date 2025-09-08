# data_downloader.py
import requests
import os
import time  # <-- New import for adding a delay
from tqdm import tqdm

def get_observations(taxon_name, is_endangered, max_results=100):  # Reduced max_results to be safer
    """Fetches observation data from the iNaturalist API for a given species."""
    base_url = "https://api.inaturalist.org/v1/observations"
    
    # Define the parameters for our API request
    params = {
        'taxon_name': taxon_name,
        'quality_grade': 'research',  # Only research-grade observations
        'media_type': 'photo',        # Only observations with photos
        'per_page': 50,               # REDUCED from 200 to avoid timeouts
        'order': 'observed_on',       # Order by date observed
        'order_by': 'desc'            # Most recent first
    }
    
    all_observations = []
    page = 1
    
    print(f"Starting to fetch data for: {taxon_name}")
    with tqdm(desc=f"Fetched observations", unit="obs", total=max_results) as pbar:
        while len(all_observations) < max_results:
            params['page'] = page
            try:
                # Added a 10-second timeout to prevent hanging
                response = requests.get(base_url, params=params, timeout=10)
                response.raise_for_status()  # Raises an exception for bad status codes (4xx or 5xx)
                data = response.json()
            except requests.exceptions.RequestException as e:
                print(f"\nRequest failed for page {page}: {e}. Skipping...")
                break  # Or use 'continue' to try the next page, but breaking is safer for now
            
            # Check if we got results
            results = data.get('results', [])
            if not results:
                break  # No more results found
            
            # Add a tag to each observation for our folder naming
            for obs in results:
                obs['endangered_status'] = 'endangered' if is_endangered else 'common'
            all_observations.extend(results)
            pbar.update(len(results)) # Update the progress bar by the number of new obs
            
            # Check if we've reached the total number of observations available
            if len(results) < params['per_page']:
                break
                
            page += 1
            time.sleep(1)  # <-- ADDED: Be nice to the API! 1 second delay between requests.
    
    # Return only the number of observations we requested
    print(f"Successfully gathered {len(all_observations)} observations for {taxon_name}.")
    return all_observations[:max_results]

def download_photos(observation_list, base_dir="./flower_images"):
    """Downloads all photos from a list of observations."""
    # Check if there are observations to process
    if not observation_list:
        print("No observations provided to download. Skipping.")
        return
        
    for observation in tqdm(observation_list, desc="Downloading photos", unit="image"):
        if not observation.get('photos'):
            continue
            
        photo_url = observation['photos'][0].get('url', '')
        if not photo_url:
            continue
            
        # Get the first photo
        obs_id = observation['id']
        # Replace the 'square' size with 'original' for the highest quality
        original_url = photo_url.replace('square', 'original')
        file_extension = original_url.split('.')[-1]
        if 'jpeg' in file_extension:
            file_extension = 'jpg' # Standardize the extension
        
        # Create a folder name based on the status and a generalized taxon name
        status = observation['endangered_status']
        # Get the first part of the scientific name for the folder
        genus_name = observation['species_guess'].split(' ')[0].lower() if observation.get('species_guess') else 'unknown'
        class_name = f"{status}_{genus_name}"
        
        save_dir = os.path.join(base_dir, class_name)
        os.makedirs(save_dir, exist_ok=True)  # Create the directory if it doesn't exist
        filename = os.path.join(save_dir, f"{obs_id}.{file_extension}")
        
        # Skip if file already exists to avoid re-downloading
        if os.path.exists(filename):
            # tqdm.write(f"Skipping existing file: {filename}") # Uncomment for verbose logging
            continue
            
        # Download and save the image
        try:
            # Added timeout for the download as well
            image_data = requests.get(original_url, timeout=10).content
            with open(filename, 'wb') as handler:
                handler.write(image_data)
        except Exception as e:
            print(f"Failed to download {original_url}: {e}")
            
    print("Download complete!")

# Main execution logic
if __name__ == "__main__":
    # Our list of species to download
    species_list = [
        {"taxon_name": "Eschscholzia californica", "endangered": False},
        # Let's start with just ONE species to test if it works.
        # {"taxon_name": "Collinsia parviflora", "endangered": False},
        # {"taxon_name": "Erysimum capitatum var. angustatum", "endangered": True},
        # {"taxon_name": "Erysimum teretifolium", "endangered": True},
    ]
    
    all_obs = []
    for species in species_list:
        print(f"\n--- Searching for: {species['taxon_name']} ---")
        obs = get_observations(species['taxon_name'], species['endangered'], max_results=50) # Start small: 50
        all_obs.extend(obs)
    
    # Now download all the photos we found
    print("\nStarting download process...")
    download_photos(all_obs, base_dir="./flower_images")