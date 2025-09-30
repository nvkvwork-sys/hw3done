// Global variables to store parsed data for use across modules.
//
// `movies` will hold an array of objects describing each movie. Each object
// has the form `{ id: number, title: string, year: number | null }` where
// `id` is the numeric movie identifier from the dataset, `title` is the
// human‑readable name, and `year` is the four‑digit release year if one
// could be extracted from the title (otherwise `null`).
let movies = [];

// `ratings` will hold an array of objects describing each user rating. Each
// entry has the form `{ userId: number, movieId: number, rating: number }`.
// The dataset uses 1‑based indexing for user and movie IDs; we keep it as
// is so that the IDs align with the embedding layer dimensions.
let ratings = [];

// After parsing, `numUsers` will be the total number of unique users found
// in the ratings, and `numMovies` will be the total number of movies parsed.
// These values are used when constructing the model to define the input
// dimensions of the embedding layers.
let numUsers = 0;
let numMovies = 0;

// Descriptive type annotations for reference only (not used at runtime):
// Movie data structure: { id: number, title: string, year: number | null }
// Rating data structure: { userId: number, movieId: number, rating: number }

/**
 * Asynchronously load and parse the MovieLens data files. This function
 * fetches `u.item` (movie metadata) and `u.data` (ratings), parses them
 * into structured arrays via the helper functions below, and populates
 * the global variables. It also computes the count of unique users which
 * is required when creating the embedding layers.
 *
 * @returns {Promise<{ movies: any[], ratings: any[], numUsers: number, numMovies: number }>} A promise that
 * resolves with an object containing the parsed movies, ratings, and
 * counts. If an error occurs during fetch or parsing, the promise is
 * rejected.
 */
async function loadData() {
    try {
        // Fetch the raw movie metadata as plain text. The file contains
        // lines formatted as `movieId|Title (Year)|...` where the rest of
        // the fields (genres, URLs) are ignored by this application.
        const movieResponse = await fetch('u.item');
        const movieText = await movieResponse.text();
        movies = parseItemData(movieText);
        // Store the number of movies for later use in the model.
        numMovies = movies.length;

        // Fetch the raw ratings. Each line is `userId\tmovieId\trating\ttimestamp`.
        const ratingResponse = await fetch('u.data');
        const ratingText = await ratingResponse.text();
        ratings = parseRatingData(ratingText);

        // Compute the number of unique users by collecting user IDs into a set.
        const uniqueUsers = new Set(ratings.map(r => r.userId));
        numUsers = uniqueUsers.size;

        console.log(`Loaded ${movies.length} movies and ${ratings.length} ratings from ${numUsers} users`);
        
        return { movies, ratings, numUsers, numMovies };
    } catch (error) {
        // In case of network or parsing errors, log and rethrow the exception
        console.error('Error loading data:', error);
        throw error;
    }
}

/**
 * Parse the contents of the `u.item` file into an array of movie objects.
 * Each line of the file is pipe‑separated and begins with the movie ID
 * followed by the title (which may include the release year in parentheses).
 * This helper extracts the numeric ID, title, and, if present, the year.
 *
 * @param {string} text The raw text content of the `u.item` file.
 * @returns {Array<{ id: number, title: string, year: number | null }>} An array of
 *   structured movie objects.
 */
function parseItemData(text) {
    const lines = text.split('\n');
    const movieData = [];
    
    for (const line of lines) {
        // Skip empty lines to avoid parsing errors.
        if (line.trim() === '') continue;
        
        const parts = line.split('|');
        // We only care about the first two fields: id and title.
        if (parts.length >= 2) {
            const id = parseInt(parts[0]);
            // Attempt to extract the title and year from the title field. The
            // movie title often ends with " (YYYY)"; a regular expression
            // captures the part before the parentheses as the title and the
            // four‑digit number as the year.
            const titleMatch = parts[1].match(/(.+)\s+\((\d{4})\)$/);
            let title = parts[1];
            let year = null;
            
            if (titleMatch) {
                title = titleMatch[1].trim();
                year = parseInt(titleMatch[2]);
            }
            
            movieData.push({
                id: id,
                title: title,
                year: year
            });
        }
    }
    
    return movieData;
}

/**
 * Parse the contents of the `u.data` file into an array of rating objects.
 * Each line of the file is tab‑separated and contains a user ID, a movie ID,
 * a rating (1–5), and a timestamp. This helper ignores the timestamp and
 * returns a structured object for each rating.
 *
 * @param {string} text The raw text content of the `u.data` file.
 * @returns {Array<{ userId: number, movieId: number, rating: number }>} An array of
 *   structured rating objects.
 */
function parseRatingData(text) {
    const lines = text.split('\n');
    const ratingData = [];
    
    for (const line of lines) {
        // Skip empty lines.
        if (line.trim() === '') continue;
        
        const parts = line.split('\t');
        // Each valid line must have at least three columns: userId, movieId, rating.
        if (parts.length >= 3) {
            ratingData.push({
                userId: parseInt(parts[0]),
                movieId: parseInt(parts[1]),
                rating: parseFloat(parts[2])
            });
        }
    }
    
    return ratingData;
}
