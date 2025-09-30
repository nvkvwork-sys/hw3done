// Global variables used across the application.
// `model` will hold the TensorFlow.js model once it has been created and trained.
// The `isTraining` flag is used to prevent predictions from being made while the
// training loop is running; it disables the UI button until training completes.
let model;
let isTraining = false;

// Initialize the application once the window has finished loading. This
// asynchronous handler orchestrates the high‑level steps: load data, populate
// the dropdown menus, and begin training the model. It wraps the process in
// a try/catch to surface any errors to the UI.
window.onload = async function() {
    try {
        // Inform the user that data loading has begun.
        updateStatus('Loading MovieLens data...');
        
        // Load movies and ratings into memory. This returns a promise which
        // resolves once both files have been fetched and parsed.
        await loadData();
        
        // After the data is available, populate the user and movie
        // dropdowns so the user can pick from the available IDs/titles.
        populateUserDropdown();
        populateMovieDropdown();
        
        // Inform the user that training is about to start.
        updateStatus('Data loaded. Training model...');
        
        // Kick off the training process. This call awaits the completion
        // of model creation and training before returning.
        await trainModel();
        
    } catch (error) {
        // If anything goes wrong during initialization, log the error and
        // display a message to the user.
        console.error('Initialization error:', error);
        updateStatus('Error initializing application: ' + error.message, true);
    }
};

/**
 * Populate the user dropdown with an option for each user ID. We assume
 * user IDs are contiguous and 1‑based, as in the MovieLens dataset. Each
 * option displays the user ID in a human‑readable format.
 */
function populateUserDropdown() {
    const userSelect = document.getElementById('user-select');
    // Clear any existing options (e.g., the "Loading..." placeholder).
    userSelect.innerHTML = '';
    
    // Create an option element for each user ID. The value used in the
    // option corresponds directly to the user ID that will be passed to
    // the model during prediction.
    for (let i = 1; i <= numUsers; i++) {
        const option = document.createElement('option');
        option.value = i;
        option.textContent = `User ${i}`;
        userSelect.appendChild(option);
    }
}

/**
 * Populate the movie dropdown with an option for each parsed movie. Each
 * option's value attribute holds the numeric movie ID while the text
 * displays the title and year if available.
 */
function populateMovieDropdown() {
    const movieSelect = document.getElementById('movie-select');
    // Clear any existing options.
    movieSelect.innerHTML = '';
    
    // Create an option for each movie in the global `movies` array. The
    // template string includes the year if one was parsed from the title.
    movies.forEach(movie => {
        const option = document.createElement('option');
        option.value = movie.id;
        option.textContent = movie.year ? `${movie.title} (${movie.year})` : movie.title;
        movieSelect.appendChild(option);
    });
}

/**
 * Create a simple Matrix Factorization model using TensorFlow.js. The model
 * learns latent representations for users and movies via embedding layers and
 * predicts a rating by taking the dot product of these latent vectors.
 *
 * @param {number} numUsers The number of unique users in the dataset.
 * @param {number} numMovies The number of movies in the dataset.
 * @param {number} latentDim The dimensionality of the latent factor vectors.
 * @returns {tf.LayersModel} An uncompiled TensorFlow.js model ready for training.
 */
function createModel(numUsers, numMovies, latentDim = 10) {
    // Define input placeholders. Each input will receive a single integer ID.
    const userInput = tf.input({ shape: [1], name: 'userInput' });
    const movieInput = tf.input({ shape: [1], name: 'movieInput' });
    
    // Embedding layer for users. This layer learns a `latentDim`‑length vector
    // for each user ID. We add 1 to `inputDim` to account for the fact that
    // user IDs in the dataset start at 1, not 0.
    const userEmbedding = tf.layers.embedding({
        inputDim: numUsers + 1,
        outputDim: latentDim,
        name: 'userEmbedding'
    }).apply(userInput);
    
    // Embedding layer for movies. Similar to the user embedding but for
    // movie IDs. Again, `inputDim` is offset by one for 1‑based indexing.
    const movieEmbedding = tf.layers.embedding({
        inputDim: numMovies + 1,
        outputDim: latentDim,
        name: 'movieEmbedding'
    }).apply(movieInput);
    
    // Flatten the 2D embeddings into 1D latent vectors so they can be
    // combined via a dot product. The flatten layer removes the extra
    // dimension introduced by the embedding layer.
    const userVector = tf.layers.flatten().apply(userEmbedding);
    const movieVector = tf.layers.flatten().apply(movieEmbedding);
    
    // Compute the dot product between the user and movie latent vectors. The
    // axes option indicates we want to multiply along the latent dimension
    // (axis 1). The result is a tensor of shape `[batchSize, 1]`.
    const dotProduct = tf.layers.dot({ axes: 1 }).apply([userVector, movieVector]);
    
    // Ensure the output tensor has shape `[batchSize, 1]`. This reshape isn't
    // strictly necessary because the dot layer already outputs the correct
    // shape, but it makes the intent explicit.
    const prediction = tf.layers.reshape({ targetShape: [1] }).apply(dotProduct);
    
    // Assemble the model with the two inputs and the scalar prediction output.
    const model = tf.model({ inputs: [userInput, movieInput], outputs: prediction });
    
    return model;
}

/**
 * Train the matrix factorization model using the global ratings array. This
 * function builds the model architecture, compiles it with an optimizer and
 * loss function, converts the raw rating records into tensors, and then
 * iteratively fits the model. Status updates are provided to the user on
 * each epoch. The predict button is disabled during training to avoid
 * concurrent predictions.
 */
async function trainModel() {
    try {
        // Set a flag to indicate training is underway and disable the UI to
        // prevent predictions while training is running.
        isTraining = true;
        document.getElementById('predict-btn').disabled = true;
        
        // Instantiate a new model. We choose 10 latent factors by default.
        model = createModel(numUsers, numMovies, 10);
        
        // Compile the model with the Adam optimizer and mean squared error
        // loss, which is appropriate for regression tasks like rating prediction.
        model.compile({
            optimizer: tf.train.adam(0.001),
            loss: 'meanSquaredError'
        });
        
        // Extract arrays of user IDs, movie IDs, and ratings from the
        // global ratings list. These will form the training data.
        const userIds = ratings.map(r => r.userId);
        const movieIds = ratings.map(r => r.movieId);
        const ratingValues = ratings.map(r => r.rating);
        
        // Convert the JavaScript arrays into 2D tensors. Each tensor has
        // shape [numExamples, 1] because each example consists of a single
        // user ID, a single movie ID, and a single rating, respectively.
        const userTensor = tf.tensor2d(userIds, [userIds.length, 1]);
        const movieTensor = tf.tensor2d(movieIds, [movieIds.length, 1]);
        const ratingTensor = tf.tensor2d(ratingValues, [ratingValues.length, 1]);
        
        // Notify the user that training has started. This message will be
        // updated on each epoch via the callback below.
        updateStatus('Training model... (This may take a moment)');
        
        // Fit the model to the training data. We use a small validation split
        // to monitor performance on unseen data. The onEpochEnd callback
        // updates the UI with the current loss after each epoch.
        await model.fit([userTensor, movieTensor], ratingTensor, {
            epochs: 10,
            batchSize: 64,
            validationSplit: 0.1,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    updateStatus(`Training epoch ${epoch + 1}/10 - loss: ${logs.loss.toFixed(4)}`);
                }
            }
        });
        
        // Clean up intermediate tensors to free GPU/CPU memory. This is
        // important in long‑running browser sessions to prevent memory leaks.
        tf.dispose([userTensor, movieTensor, ratingTensor]);
        
        // Inform the user that training is complete and re‑enable the
        // prediction button.
        updateStatus('Model training completed successfully!');
        document.getElementById('predict-btn').disabled = false;
        isTraining = false;
        
    } catch (error) {
        // Handle any errors that occur during training. In a production
        // application, you might provide more granular error reporting.
        console.error('Training error:', error);
        updateStatus('Error training model: ' + error.message, true);
        isTraining = false;
    }
}

/**
 * Predict a movie rating for the selected user and movie. This function
 * validates the current state (ensuring training has finished and a user
 * and movie have been selected), constructs input tensors for the model,
 * invokes the model to obtain a prediction, and then displays the result.
 */
async function predictRating() {
    // Do not allow predictions while the model is training. Inform the user
    // that they must wait until training completes.
    if (isTraining) {
        updateResult('Model is still training. Please wait...', 'medium');
        return;
    }
    
    // Retrieve and parse the selected user and movie IDs from the DOM.
    const userId = parseInt(document.getElementById('user-select').value);
    const movieId = parseInt(document.getElementById('movie-select').value);
    
    // Validate the selections. If either is missing, prompt the user to make
    // a selection and abort the prediction.
    if (!userId || !movieId) {
        updateResult('Please select both a user and a movie.', 'medium');
        return;
    }
    
    try {
        // Construct 2D tensors for the inputs. The model expects inputs
        // shaped [batchSize, 1], so we wrap the single IDs in nested arrays.
        const userTensor = tf.tensor2d([[userId]]);
        const movieTensor = tf.tensor2d([[movieId]]);
        
        // Use the model to predict the rating. The returned tensor holds
        // predictions for each input pair (here just one). Use `.data()`
        // to asynchronously read the values into a typed array.
        const prediction = model.predict([userTensor, movieTensor]);
        const rating = await prediction.data();
        const predictedRating = rating[0];
        
        // Dispose of the input and output tensors to release memory.
        tf.dispose([userTensor, movieTensor, prediction]);
        
        // Find the human‑readable movie title for display purposes. If the
        // movie cannot be found (which should not happen), fall back to
        // showing the numeric ID.
        const movie = movies.find(m => m.id === movieId);
        const movieTitle = movie ? (movie.year ? `${movie.title} (${movie.year})` : movie.title) : `Movie ${movieId}`;
        
        // Choose a CSS class based on the predicted rating to visually
        // categorize it as high, medium, or low. These classes control
        // background color and border styling in the result area.
        let ratingClass = 'medium';
        if (predictedRating >= 4) ratingClass = 'high';
        else if (predictedRating <= 2) ratingClass = 'low';
        
        // Display the prediction in the result area, formatting the rating
        // to two decimal places for readability.
        updateResult(
            `Predicted rating for User ${userId} on "${movieTitle}": <strong>${predictedRating.toFixed(2)}/5</strong>`,
            ratingClass
        );
        
    } catch (error) {
        // Handle any errors that occur during prediction. The UI will
        // reflect that an error occurred by styling the result as low.
        console.error('Prediction error:', error);
        updateResult('Error making prediction: ' + error.message, 'low');
    }
}

// -----------------------------------------------------------------------------
// UI helper functions
//
// These small functions centralize the logic for updating the status and
// result areas of the page. By keeping UI manipulation in one place, the
// rest of the code can focus on data processing and machine learning logic.

/**
 * Update the status area with a message. Optionally indicate that the
 * message represents an error which changes the styling accordingly.
 *
 * @param {string} message The message to display to the user.
 * @param {boolean} [isError=false] Whether to style the status as an error.
 */
function updateStatus(message, isError = false) {
    const statusElement = document.getElementById('status');
    statusElement.textContent = message;
    // Change border and background colors based on the type of message.
    statusElement.style.borderLeftColor = isError ? '#e74c3c' : '#3498db';
    statusElement.style.background = isError ? '#fdedec' : '#f8f9fa';
}

/**
 * Update the result area with HTML content and apply a classification class.
 * The `className` parameter should be one of '', 'high', 'medium', or 'low'
 * which correspond to different color codings defined in the CSS.
 *
 * @param {string} message The HTML string to set as the result content.
 * @param {string} [className=''] A classification string affecting styling.
 */
function updateResult(message, className = '') {
    const resultElement = document.getElementById('result');
    resultElement.innerHTML = message;
    // Assign a composite class. The base `result` class defines general
    // styling and the optional classification suffix adjusts colors.
    resultElement.className = `result ${className}`;
}
