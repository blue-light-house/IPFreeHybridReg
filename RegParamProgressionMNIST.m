% Plots the progression of the regularization parameters
% AV 2025-07-14

% Loads the data
load('MNISTload_OLD.mat', 'standardizedMNISTfull', 'trainingLabels')

% Sets dimension to project to and uses BWrandomproject to project
projectDim = 2^10;
projectedTraining = BWrandomProject(standardizedMNISTfull, projectDim, "relu");

% Converts training labels for use
convertedLabels = BWconvertOutputVector(trainingLabels, 10);

% Outdated code
% [X, info] = IRhybrid_lslu(projectedTraining, convertedLabels);

% Creates an empty matrix to fill with training data
trainedMat = zeros(projectDim, 10);

% IR options
options = IRset('RegParam', 'wGCV', 'GCVweight', 'adapt', 'IterBar', 'off', 'NoStop', 'on', 'Reorth', 'off', 'ComputeNorms', 'off');

% For loop that stores values in matrix and collection of structs
for idx = 1:10
    [trainedMat(:,idx), info(idx)] = IRhybrid_lslu(projectedTraining, convertedLabels(:,idx), 100, options);
end

% Empty regularization progression matrix for data
regularizationProgression = zeros(100, 10); 

% Retrieves regularization parameter and inserts into matrix
RegPcell = cell(1,10);
maxLen = 0;
for idx = 1:10
    RegPcell{idx} = info(idx).RegP(:);   % ensure column
    maxLen = max(maxLen, numel(RegPcell{idx}));
end

% Skipping white in the colormap
numLines = 10;
allColors = colorcube(numLines + 1);
isWhite = allColors(:,1) == 1 & allColors(:,2) == 1 & allColors(:,3) == 1;
colors = allColors(~isWhite, :);

% Plotting regularization progression
figure; hold on;
for i = 1:10
    plot(RegPcell{i}, 'LineWidth', 2, ...
        'Color', colors(i,:), ...
        'DisplayName', sprintf('info(%d)', i));
end
hold off
xlabel('Iteration');
ylabel('Regularization parameter \lambda');
title('Regularization values (variable iteration counts)');
legend show

