function [X, AX, testAX, results, times] = testingCIFAR(numSamples, maxNum, func)
    % testingCIFAR Tests CIFAR model
    % Given a number of samples to train off of, a maximum number of
    % iterations to go through, and the function to use (LSQR or LSLU),
    % tests the CIFAR dataset with hybrid learning and creates a graph.
    % TM 2025-06-30
    % TM 2025-08-27
    
    rng('default');
    
    % ====================================
    % Imports training data from file and selects randomly
    
    trainingData = zeros(50000,32*32*3);
    trainingLabels = zeros(50000, 1);
    
    matNames = ["data_batch_1.mat","data_batch_2.mat","data_batch_3.mat","data_batch_4.mat","data_batch_5.mat"];
    for idx = 0:4
        trainingData(((idx*10000)+1):((idx*10000)+10000),1:(32*32*3)) = cast(load(matNames(idx+1), "data").data, "double");
        trainingLabels(((idx*10000)+1):((idx*10000)+10000),1) = cast(load(matNames(idx+1), "labels").labels, "double");
    end
    
    randIDX = randperm(50000);
    trainingDataTrunc = trainingData(sort(randIDX(1:numSamples)),:);
    trainingLabelsTrunc = trainingLabels(sort(randIDX(1:numSamples)),:);

    % ====================================
    % Standardizes training data
    % Converts output labels into matrix

    trainingDataStandard = standardizeArray(trainingDataTrunc);
    convertedLabels = convertOutputVector(trainingLabelsTrunc, 10);

    % ====================================
    % Imports testing data from file and selects randomly

    randTIDX = randperm(10000);
    testData = cast(load("test_batch.mat", "data").data(sort(randTIDX(1:numSamples)),:), "double");
    testLabels = cast(load("test_batch.mat", "labels").labels(sort(randTIDX(1:numSamples)),:), "double");
    size(testData)

    % ====================================
    % Standardizes testing data
    % Converts output labels into matrix

    testingDataStandard = BWstandardizeArray(testData);
    convertedTestLabels = BWconvertOutputVector(testLabels, 10);

    % ====================================
    % Repeatedly runs hybrid regression
    % Records error and time taken

    numFeatures = [2^4, 2^5, 2^6, 2^7, 2^8, 2^9, 2^10, 2^11, 2^12, 2^13, 2^14, 2^15];
    error = zeros(1,12,7);
    times = zeros(1,12,7);
    func = lower(func);
    for idx = 1:maxNum
        % idx tracks iterations (from 2^4 up to 2^10)
        % maxNum should be between 1 and 7, inclusive!
        for edx = idx+3:15
            % edx tracks number of features (from 2^4 up to 2^15)
            timerVal = tic;
            projectedCIFAR = randomProject(trainingDataStandard, 2^edx, "relu");
            projectedTestCIFAR = randomProject(testingDataStandard,2^edx,"relu");
            if func == "lsqr" %| func == "hybrid_lsqr"
                %[X, AX] = CtrainingCIFAR(numSamples,2^(3+idx), 2^edx, "relu", projectedCIFAR, convertedLabels);
                projectDim = 2^edx;
                iterations = 2^(3+idx);
                X = zeros(projectDim, 10);
                options = IRset('Reorth', 'off', 'NoStop', 'off', 'IterBar', 'off', 'ComputeNorms', 'off', 'RegParam', 'gcv');

                for odx = 1:10
                    X(:,odx) = IRhybrid_lsqr(projectedCIFAR, convertedLabels(:,odx), iterations, options);
                end
                AX = projectedMNIST * X;
            elseif func == "lslu" %| func == "hybrid_lslu"
                %[X, AX] = CtrainingLSLU_CIFAR(numSamples,2^(3+idx), 2^edx, "relu", projectedCIFAR, convertedLabels);
                projectDim = 2^edx;
                iterations = 2^(3+idx);
                X = zeros(projectDim, 10);
                options = IRset('Reorth', 'off', 'NoStop', 'off', 'IterBar', 'off', 'ComputeNorms', 'off', 'RegParam', 'wgcv', 'GCVweight', 'adapt');

                for odx = 1:10
                    X(:,odx) = IRhybrid_lslu(projectedCIFAR, convertedLabels(:,odx), iterations, options);
                end
                AX = projectedMNIST * X;
            end
            testAX = projectedTestCIFAR * X;
            error(1, edx-3,idx) = (1/(2*numSamples))*norm(testAX - convertedTestLabels,"fro")^2;
                
            times(1, edx-3,idx) = toc(timerVal);

            fprintf("\nJUST COMPLETED\nIterations: 2^{%d}\nFeatures: 2^{%d}\n\n", idx+3, edx)
        end
    end

    % ====================================
    % Graphs collected data

    figure
    
    for idx = 1:maxNum
        semilogy(log2(numFeatures(1,idx:12)), error(1,idx:12,idx), "-x");   
        hold on;
    end

    xticks = 4:15;
    set(gca, 'XTick', xticks);
    for j = 1:length(xticks)
        xtl{j} = [strcat('2^{',num2str(xticks(j)),'}')];
    end
    set(gca, 'XTickLabel', xtl)

    yticks = 10^(-1):10^(-5);

    title(sprintf("Test Error for Hybrid %s Method on CIFAR Data",upper(func)))
    xlabel("Number of Features m")
    ylabel("Error")
    legend("iter=2^4","iter=2^5","iter=2^6","iter=2^7","iter=2^8","iter=2^9","iter=2^{10}", 'location', 'southwest')
    hold off;

    % ====================================
    % Saves collected data
    
    results = error;
    
end
