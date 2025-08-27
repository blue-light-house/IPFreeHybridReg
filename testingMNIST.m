function [X, AX, testAX, results, times] = testingMNIST(numSamples, maxNum, func)
    % testingMNIST Tests MNIST model
    % Given a number of samples to train off of, a maximum number of
    % iterations to go through, and the function to use (LSQR or LSLU),
    % tests the MNIST dataset with hybrid learning and creates a graph.
    % TM 2025-06-23
    % TM 2025-08-27
    
    rng('default');

    % ====================================
    % Imports training data from file and selects randomly

    % The following .mat file represents the entirety of the MNIST data
    % set, loaded from the binary files then normalized and standardized.
    % As the standardization process takes a significant amount of time,
    % this data is saved for later testing.
    
    randIDX = randperm(60000);
    loadedLabels = load("MNISTload_OLD.mat", "trainingLabels").trainingLabels(randIDX(1:numSamples),:);
    standardizedMNIST = load("MNISTload_OLD.mat", "standardizedMNISTfull").standardizedMNISTfull(randIDX(1:numSamples),:);
    convertedLabels = convertOutputVector(loadedLabels, 10);
    
    % ====================================
    % Imports testing data from file and selects randomly

    randTIDX = randperm(10000);
    testLabels = load("MNISTload_OLD.mat", "testingLabels").testingLabels(randTIDX(1:min(10000,numSamples)),:);
    standardizedTestMNIST = load("MNISTload_OLD.mat", "standardizedTestMNISTfull").standardizedTestMNISTfull(randTIDX(1:min(10000,numSamples)),:);
    
    % ====================================
    % Converts output labels into matrix

    convertedTestLabels = convertOutputVector(testLabels, 10);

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
            projectedMNIST = randomProject(standardizedMNIST, 2^edx, "relu");
            projectedTestMNIST = randomProject(standardizedTestMNIST,2^edx,"relu");
            if func == "lsqr" %| func == "hybrid_lsqr"
                projectDim = 2^edx;
                iterations = 2^(3+idx);
                X = zeros(projectDim, 10);
                options = IRset('Reorth', 'on', 'NoStop', 'on', 'IterBar', 'off', 'RegParam', 'gcv');

                for odx = 1:10
                    X(:,odx) = IRhybrid_lsqr(projectedMNIST, convertedLabels(:,odx), iterations, options);
                end
                AX = projectedMNIST * X;
            elseif func == "lslu" %| func == "hybrid_lslu"
                projectDim = 2^edx;
                iterations = 2^(3+idx);
                X = zeros(projectDim, 10);
                options = IRset('Reorth', 'off', 'NoStop', 'off', 'IterBar', 'off', 'ComputeNorms', 'off', 'RegParam', 'wgcv', 'GCVweight', 'adapt');

                for odx = 1:10
                    X(:,odx) = IRhybrid_lslu(projectedMNIST, convertedLabels(:,odx), iterations, options);
                end
                AX = projectedMNIST * X;
            elseif func == "slslu"
                projectDim = 2^edx;
                iterations = 2^(3+idx);
                X = zeros(projectDim, 10);
                options = IRset('Reorth', 'off', 'NoStop', 'off', 'IterBar', 'off', 'ComputeNorms', 'off', 'RegParam', 'wgcv', 'GCVweight', 'adapt');
                %options = IRset('Reorth', 'off', 'NoStop', 'off', 'IterBar', 'off', 'ComputeNorms', 'off', 'RegParam', 0, 'GCVweight', 'adapt');
                
                sketchDim = 10*(iterations)+1;
                
                % A l by m matrix where each item is drawn from a Gaussian
                % distribution with mean 0 and variance 1/l

                % random in matlab takes sigma (standard deviation) as an
                % argument, not variance (sigma^2)

                Sone = random('Normal', 0, 1/(sketchDim^0.5), sketchDim, projectDim);
                Stwo = random('Normal', 0, 1/(sketchDim^0.5), sketchDim, numSamples);

                for odx = 1:10
                    X(:,odx) = SketchHybrid_lslu(projectedMNIST, convertedLabels(:,odx), Sone, Stwo, iterations, options);
                end
                AX = projectedMNIST * X;
            end
            testAX = projectedTestMNIST * X;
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

    title(sprintf("Test Error for Hybrid %s Method on MNIST Data",upper(func)))
    xlabel("Number of Features m")
    ylabel("Error")
    legend("iter=2^4","iter=2^5","iter=2^6","iter=2^7","iter=2^8","iter=2^9","iter=2^{10}", 'location', 'northwest')
    hold off;

    % ====================================
    % Saves collected data
    
    results = error;
    
end
