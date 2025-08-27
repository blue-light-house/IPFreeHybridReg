function outputMatrix = convertOutputVector(outputVector, numFeatures)
    %BWconvertOutputVector Given a vector of classified features, converts
    %to a sparse, discrete matrix
    % Given an n-vector of classifications with m total options, creates an
    % n by m output matrix with a 1 in the corresponding feature for each
    % row, and 0 otherwise
    % TM 2025-06-18
    
    % Adds 1 to all images. We assume features are nonnegative integers;
    % this helps Matlab index into our array
    outputVector = outputVector + ones(size(outputVector, 1), 1);

    % Creates all-zero array of appropriate size
    outputMatrix = zeros(size(outputVector, 1), numFeatures);
    
    % Iterates through each image and marks the appropriate feature in the
    % matrix
    for idx = 1:size(outputVector, 1)
        outputMatrix(idx, outputVector(idx)) = 1;
    end
end