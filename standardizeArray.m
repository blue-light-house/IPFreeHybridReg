function standardizedArray = standardizeArray(loadedArray)
    % standardizeArray Standardizes an array of data
    % Given an array of numbers, standardizes to a mean of 0 and a standard
    % deviation of 1
    % TM 2025-06-18

    numItems = size(loadedArray,1);
    
    means = mean(loadedArray');
    sDev = std(loadedArray');


    idxK = 0;

    for idx = 1:numItems
        standardizedArray(idx,:) = (loadedArray(idx,:) - means(idx))/sDev(idx);
        if idx > idxK + 1000
            idxK = idxK + 1000;
            fprintf("\nStandardized %d so far\n", idxK)
        end
    end
end