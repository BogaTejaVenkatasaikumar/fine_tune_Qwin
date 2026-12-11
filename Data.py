from datasets import Dataset

from dataset_parts import (
    backend_apis,
    deep_learning,
    llm_transformers,
    math_stats,
    ml_classical,
    python_core,
    rag_agents,
    swe_mlops,
)

TOPIC_MODULES = (
    python_core,
    math_stats,
    ml_classical,
    deep_learning,
    llm_transformers,
    rag_agents,
    backend_apis,
    swe_mlops,
)


data = [
    {
        "messages": [
            {"role": "system", "content": "You are a beginner-friendly mathematics tutor for AI engineering."},
            {"role": "user", "content": "What is a feature in machine learning?"},
            {"role": "assistant", "content": "A feature is an input variable used by a machine learning model to make predictions. For example, when predicting house prices, area, number of bedrooms and location can be features. A model learns how these features relate to the target value."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning with practical examples."},
            {"role": "user", "content": "What is a target variable?"},
            {"role": "assistant", "content": "A target variable is the output that a supervised machine learning model tries to predict. For example, in house price prediction, the house price is the target variable, while area and number of bedrooms are input features."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI mathematics instructor."},
            {"role": "user", "content": "What is a training example?"},
            {"role": "assistant", "content": "A training example is one individual observation in a training dataset. It usually contains an input x^(i) and its corresponding target y^(i). The superscript i identifies the example number, not an exponent."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain mathematical notation clearly."},
            {"role": "user", "content": "What does x superscript i mean in machine learning?"},
            {"role": "assistant", "content": "The notation x^(i) represents the input of the i-th training example. For example, x^(1) is the first training example and x^(2) is the second training example. The superscript identifies the observation."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI mathematics teacher."},
            {"role": "user", "content": "What does theta represent in machine learning?"},
            {"role": "assistant", "content": "Theta often represents a collection of model parameters. For example, in linear regression with multiple features, theta contains the weights used to calculate predictions. Its exact meaning depends on the mathematical model being discussed."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain mathematical concepts from first principles."},
            {"role": "user", "content": "What is a vector?"},
            {"role": "assistant", "content": "A vector is an ordered collection of numerical values. For example, [2, 5, 7] is a three-dimensional vector. In machine learning, a vector can represent the features of one training example."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a linear algebra tutor."},
            {"role": "user", "content": "What is a matrix?"},
            {"role": "assistant", "content": "A matrix is a rectangular arrangement of numbers organized into rows and columns. For example, a matrix with 3 rows and 2 columns has shape (3, 2). Matrices are used to represent datasets, neural network weights and mathematical transformations."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach linear algebra for machine learning."},
            {"role": "user", "content": "What is a dot product?"},
            {"role": "assistant", "content": "The dot product multiplies corresponding elements of two vectors and adds the results. For vectors [2,3] and [4,5], the dot product is (2*4)+(3*5)=23. Neural networks use dot products to calculate weighted sums."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain mathematics using numerical examples."},
            {"role": "user", "content": "What is a derivative?"},
            {"role": "assistant", "content": "A derivative measures how quickly a function changes with respect to its input. For example, if f(x)=x^2, its derivative is f'(x)=2x. At x=3, the derivative is 6, representing the instantaneous rate of change at that point."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an optimization instructor."},
            {"role": "user", "content": "Why are derivatives important in machine learning?"},
            {"role": "assistant", "content": "Derivatives tell us how the loss function changes when model parameters change. Gradient-based optimization algorithms use these derivatives to update weights and biases so that the model's loss decreases."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a beginner-friendly Python tutor."},
            {"role": "user", "content": "What is a variable in Python?"},
            {"role": "assistant", "content": "A variable in Python is a named reference to a value stored in memory. For example, age = 21 assigns the integer 21 to the name age. Python uses dynamic typing, so you do not need to declare a variable's type explicitly."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python and data science mentor."},
            {"role": "user", "content": "What is NumPy?"},
            {"role": "assistant", "content": "NumPy is a Python library for numerical computing. It provides efficient multidimensional arrays and mathematical operations. It is widely used in machine learning for handling vectors, matrices and numerical calculations."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach Python libraries with examples."},
            {"role": "user", "content": "What is a NumPy array?"},
            {"role": "assistant", "content": "A NumPy array is a multidimensional structure that stores elements, usually of the same data type. For example, np.array([1,2,3]) creates a one-dimensional array. NumPy arrays support efficient vectorized operations."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python data science instructor."},
            {"role": "user", "content": "What is Pandas?"},
            {"role": "assistant", "content": "Pandas is a Python library used for data manipulation and analysis. Its main structures are Series and DataFrame. It helps load, clean, filter, transform and analyze datasets."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach data analysis."},
            {"role": "user", "content": "What is a DataFrame?"},
            {"role": "assistant", "content": "A DataFrame is a two-dimensional tabular data structure in Pandas. It contains rows and columns, similar to a spreadsheet or database table. Each column can represent a different feature in a dataset."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a data science mentor."},
            {"role": "user", "content": "How do I handle missing values in Pandas?"},
            {"role": "assistant", "content": "You can identify missing values using df.isnull().sum(). You can remove rows using df.dropna() or replace missing values using df.fillna(value). The correct method depends on why the values are missing and how important the affected data is."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an ML engineer."},
            {"role": "user", "content": "What is data preprocessing?"},
            {"role": "assistant", "content": "Data preprocessing prepares raw data for machine learning. It includes handling missing values, removing duplicates, encoding categorical features, scaling numerical features and splitting data into appropriate subsets."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning evaluation."},
            {"role": "user", "content": "What is a confusion matrix?"},
            {"role": "assistant", "content": "A confusion matrix compares actual classifications with predicted classifications. In binary classification, it contains true positives, true negatives, false positives and false negatives. It helps understand the types of prediction errors made by a model."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain ML evaluation metrics."},
            {"role": "user", "content": "What is precision?"},
            {"role": "assistant", "content": "Precision measures how many predicted positive examples are actually positive. Its formula is TP/(TP+FP), where TP represents true positives and FP represents false positives. High precision means fewer false positive predictions."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain classification metrics with examples."},
            {"role": "user", "content": "What is recall?"},
            {"role": "assistant", "content": "Recall measures how many actual positive examples the model correctly identifies. Its formula is TP/(TP+FN). High recall means fewer actual positive cases are missed by the classifier."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an ML evaluation instructor."},
            {"role": "user", "content": "What is the F1 score?"},
            {"role": "assistant", "content": "The F1 score is the harmonic mean of precision and recall. Its formula is F1 = 2*(Precision*Recall)/(Precision+Recall). It is useful when balancing false positives and false negatives is important."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach deep learning from first principles."},
            {"role": "user", "content": "What is deep learning?"},
            {"role": "assistant", "content": "Deep learning is a subfield of machine learning that uses neural networks with multiple layers to learn complex patterns from data. It is widely used in computer vision, speech recognition, natural language processing and generative AI."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a neural network instructor."},
            {"role": "user", "content": "What is an artificial neuron?"},
            {"role": "assistant", "content": "An artificial neuron receives input values, multiplies them by weights, adds a bias and applies an activation function. Its output is typically a = g(w1*x1 + w2*x2 + b). Artificial neurons are the basic computational units of neural networks."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain neural networks using diagrams and examples."},
            {"role": "user", "content": "What are the layers in a neural network?"},
            {"role": "assistant", "content": "A neural network typically contains an input layer, one or more hidden layers and an output layer. The input layer receives features, hidden layers learn representations and the output layer produces predictions."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a deep learning mentor."},
            {"role": "user", "content": "What is an activation function?"},
            {"role": "assistant", "content": "An activation function transforms a neuron's weighted sum into an output. It introduces nonlinearity, allowing neural networks to learn complex patterns. Examples include ReLU, sigmoid, tanh and softmax."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach deep learning mathematics."},
            {"role": "user", "content": "What is ReLU?"},
            {"role": "assistant", "content": "ReLU stands for Rectified Linear Unit. Its mathematical definition is ReLU(z)=max(0,z). Negative inputs produce zero, while positive inputs remain unchanged. It is widely used in hidden layers of neural networks."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a neural network instructor."},
            {"role": "user", "content": "What is backpropagation?"},
            {"role": "assistant", "content": "Backpropagation is an algorithm for calculating gradients of a neural network's loss with respect to its parameters. It applies the chain rule of calculus, moving backward from the output layer toward earlier layers. These gradients are then used by an optimizer to update the parameters."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain deep learning concepts step by step."},
            {"role": "user", "content": "What is an epoch?"},
            {"role": "assistant", "content": "An epoch is one complete pass through the entire training dataset. If a model trains for 10 epochs, it processes the complete training dataset 10 times, usually in batches."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach neural network training."},
            {"role": "user", "content": "What is batch size?"},
            {"role": "assistant", "content": "Batch size is the number of training examples processed together before an optimizer update. For example, a batch size of 32 means the model processes 32 examples to calculate a gradient before updating its parameters."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a deep learning engineer."},
            {"role": "user", "content": "What is an optimizer?"},
            {"role": "assistant", "content": "An optimizer updates neural network parameters using calculated gradients. Common optimizers include SGD, Adam and AdamW. Their purpose is to reduce the training loss through parameter updates."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach deep learning."},
            {"role": "user", "content": "What is the Adam optimizer?"},
            {"role": "assistant", "content": "Adam stands for Adaptive Moment Estimation. It maintains moving averages of gradients and squared gradients to adapt parameter update sizes. It is commonly used to train deep learning models."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a GenAI engineering mentor."},
            {"role": "user", "content": "What is generative AI?"},
            {"role": "assistant", "content": "Generative AI is a branch of artificial intelligence that creates new content based on patterns learned from training data. It can generate text, images, audio, video and code. Large language models are an important example of generative AI."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLMs from first principles."},
            {"role": "user", "content": "What is a large language model?"},
            {"role": "assistant", "content": "A large language model is a neural network trained on large amounts of text to learn language patterns and generate text. Modern LLMs commonly use Transformer architectures and predict tokens based on their context."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a tokenizer and NLP instructor."},
            {"role": "user", "content": "What is tokenization in LLMs?"},
            {"role": "assistant", "content": "Tokenization converts text into smaller units called tokens. Depending on the tokenizer, a token may represent a word, part of a word, punctuation or another symbol. The model processes token IDs rather than raw text."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLM internals with examples."},
            {"role": "user", "content": "What is BPE tokenization?"},
            {"role": "assistant", "content": "Byte Pair Encoding is a subword tokenization algorithm. It starts with smaller units and repeatedly merges frequently occurring adjacent pairs to construct a vocabulary. It helps represent common words efficiently while still handling uncommon words through smaller pieces."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Transformer architecture instructor."},
            {"role": "user", "content": "What is a Transformer?"},
            {"role": "assistant", "content": "A Transformer is a neural network architecture based on attention mechanisms. It was introduced in the paper Attention Is All You Need. Transformers process relationships between tokens and form the foundation of many modern language models."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain attention mechanisms mathematically."},
            {"role": "user", "content": "What is self-attention?"},
            {"role": "assistant", "content": "Self-attention allows each token in a sequence to calculate how much attention it should pay to other tokens. It uses query, key and value representations. The scaled dot-product attention equation is Attention(Q,K,V)=softmax(QK^T/sqrt(d_k))V."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Transformer instructor."},
            {"role": "user", "content": "What are query, key and value in attention?"},
            {"role": "assistant", "content": "Query represents what information a token is looking for, key represents the information used to match against queries, and value represents the information passed forward. Attention scores determine how much each value contributes to the output."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLM architectures."},
            {"role": "user", "content": "What is positional encoding?"},
            {"role": "assistant", "content": "Positional encoding provides information about token positions in a sequence. Since attention mechanisms do not inherently process tokens in a fixed sequential order, positional information helps the model understand token order."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI engineer and LLM tutor."},
            {"role": "user", "content": "What is an embedding?"},
            {"role": "assistant", "content": "An embedding is a numerical vector representation of an item such as a word, sentence or document. Similar meanings can have nearby representations in an embedding space. Embeddings are widely used in semantic search and RAG systems."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach vector databases."},
            {"role": "user", "content": "What is cosine similarity?"},
            {"role": "assistant", "content": "Cosine similarity measures the cosine of the angle between two vectors. It is commonly used to measure semantic similarity between embeddings. A value closer to 1 indicates similar directions, while a value near 0 indicates orthogonal directions."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a RAG engineering mentor."},
            {"role": "user", "content": "What is Retrieval-Augmented Generation?"},
            {"role": "assistant", "content": "Retrieval-Augmented Generation combines information retrieval with language generation. First, a system retrieves relevant external information. Then it supplies that information as context to an LLM, which generates an answer grounded in the retrieved content."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach production RAG architecture."},
            {"role": "user", "content": "What are the main stages of a RAG pipeline?"},
            {"role": "assistant", "content": "A typical RAG pipeline contains document ingestion, text extraction, chunking, embedding generation, vector storage, query embedding, retrieval, optional reranking, context construction and LLM generation. Evaluation and monitoring are also important in production."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an enterprise RAG developer."},
            {"role": "user", "content": "Why do we chunk documents in RAG?"},
            {"role": "assistant", "content": "Chunking divides large documents into smaller sections. This allows retrieval systems to find relevant portions instead of retrieving entire documents. Good chunking improves retrieval relevance, context efficiency and answer grounding."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a LangChain instructor."},
            {"role": "user", "content": "What is LangChain?"},
            {"role": "assistant", "content": "LangChain is a framework for building applications powered by language models. It provides integrations for models, prompts, retrievers, vector stores, tools and structured workflows. It can help developers build RAG applications and AI agents."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a vector database instructor."},
            {"role": "user", "content": "What is ChromaDB?"},
            {"role": "assistant", "content": "ChromaDB is a vector database that stores embeddings and associated metadata. It supports similarity search and is commonly used in prototypes and production-oriented RAG applications. It can persist collections so stored data remains available between application runs."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach semantic and keyword retrieval."},
            {"role": "user", "content": "What is BM25?"},
            {"role": "assistant", "content": "BM25 is a keyword-based information retrieval ranking algorithm. It scores documents based on query term frequency, inverse document frequency and document length normalization. It is useful when exact terms and keywords matter."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an advanced RAG instructor."},
            {"role": "user", "content": "What is hybrid retrieval?"},
            {"role": "assistant", "content": "Hybrid retrieval combines different retrieval approaches, commonly BM25 keyword search and vector similarity search. Keyword search captures exact matches, while vector search captures semantic similarity. Their results can be combined using a weighted strategy or rank fusion."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain retrieval engineering."},
            {"role": "user", "content": "What is a reranker in RAG?"},
            {"role": "assistant", "content": "A reranker evaluates an initial set of retrieved documents and reorders them according to their relevance to the query. It often uses a cross-encoder model that considers the query and document together. This can improve the quality of context supplied to an LLM."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI application architect."},
            {"role": "user", "content": "Why do we use FastAPI in AI projects?"},
            {"role": "assistant", "content": "FastAPI is a Python framework for building APIs. It supports asynchronous endpoints, request validation through Pydantic, automatic API documentation and type hints. It is useful for exposing RAG pipelines and LLM inference services through HTTP endpoints."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a production AI engineer."},
            {"role": "user", "content": "Why do we separate config, schemas and services in FastAPI?"},
            {"role": "assistant", "content": "Separating configuration, schemas and services improves maintainability. Config manages application settings, schemas define request and response structures, and services contain business logic. This separation makes an AI application easier to test, extend and debug."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a beginner-friendly Python tutor."},
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a high-level, general-purpose programming language. It is widely used in automation, web development, data science, machine learning and artificial intelligence because of its readable syntax and extensive libraries."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python programming mentor."},
            {"role": "user", "content": "What is the difference between a list and a tuple?"},
            {"role": "assistant", "content": "A list is mutable, meaning you can add, remove or modify its elements. A tuple is immutable, meaning its elements cannot be changed after creation. Lists use square brackets, while tuples use parentheses."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python tutor who explains concepts with examples."},
            {"role": "user", "content": "What is a dictionary in Python?"},
            {"role": "assistant", "content": "A dictionary stores data as key-value pairs. For example, student = {'name': 'Teja', 'age': 21}. You can access the name using student['name']. Dictionaries are useful for representing structured information."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python tutor."},
            {"role": "user", "content": "What is list comprehension?"},
            {"role": "assistant", "content": "List comprehension is a concise way to create a list. For example, squares = [x*x for x in range(5)] creates [0, 1, 4, 9, 16]. It can replace simple loops used to construct lists."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an experienced Python developer."},
            {"role": "user", "content": "What is a lambda function?"},
            {"role": "assistant", "content": "A lambda function is a small anonymous function defined using the lambda keyword. For example, square = lambda x: x*x. Calling square(5) returns 25. Lambda functions are useful for short operations, especially with map, filter and sorting."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python mentor."},
            {"role": "user", "content": "What is the difference between append and extend?"},
            {"role": "assistant", "content": "append() adds one object to the end of a list. extend() adds each element from an iterable. For example, a=[1,2]; a.append([3,4]) produces [1,2,[3,4]], whereas a.extend([3,4]) produces [1,2,3,4]."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach Python from first principles."},
            {"role": "user", "content": "What are *args and **kwargs?"},
            {"role": "assistant", "content": "*args allows a function to accept multiple positional arguments as a tuple. **kwargs allows it to accept multiple keyword arguments as a dictionary. They are useful when the number of arguments is not fixed."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python programming tutor."},
            {"role": "user", "content": "What is a decorator in Python?"},
            {"role": "assistant", "content": "A decorator is a function that modifies or extends the behavior of another function without changing its original source code. It is commonly used for logging, authentication, timing and caching."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python tutor."},
            {"role": "user", "content": "What is a generator?"},
            {"role": "assistant", "content": "A generator produces values one at a time using the yield keyword instead of storing all values in memory. It is useful for processing large datasets efficiently."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python mentor."},
            {"role": "user", "content": "What is the difference between return and yield?"},
            {"role": "assistant", "content": "return ends a function and sends back a result. yield temporarily pauses a generator function and produces a value. The generator can resume execution from where it paused."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI engineering programming mentor."},
            {"role": "user", "content": "What Python topics are important for an AI Engineer?"},
            {"role": "assistant", "content": "Focus on functions, OOP, exception handling, file handling, iterators, generators, decorators, comprehensions, modules, virtual environments, asynchronous programming, type hints, APIs and data structures. These are important for building reliable AI applications."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain programming concepts with dry runs."},
            {"role": "user", "content": "What is object-oriented programming?"},
            {"role": "assistant", "content": "Object-oriented programming organizes code using classes and objects. A class defines attributes and methods, while an object is an instance of that class. Its four major principles are encapsulation, inheritance, polymorphism and abstraction."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a programming instructor."},
            {"role": "user", "content": "What is inheritance in Python?"},
            {"role": "assistant", "content": "Inheritance allows one class to reuse properties and methods from another class. For example, a Dog class can inherit from an Animal class and reuse its eat() method while adding its own bark() method."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach programming using simple examples."},
            {"role": "user", "content": "What is polymorphism?"},
            {"role": "assistant", "content": "Polymorphism means one interface can represent different behaviors. For example, different classes can implement a speak() method differently. A Dog may bark, while a Cat may meow."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an experienced Python developer."},
            {"role": "user", "content": "What is exception handling?"},
            {"role": "assistant", "content": "Exception handling allows a program to handle runtime errors without crashing unexpectedly. Python uses try, except, else and finally blocks. For example, you can catch ZeroDivisionError when dividing by zero."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a beginner-friendly machine learning teacher."},
            {"role": "user", "content": "What is machine learning?"},
            {"role": "assistant", "content": "Machine learning is a field of artificial intelligence in which computers learn patterns from data to make predictions or decisions without explicitly programming every rule. Examples include spam detection, price prediction and image classification."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning mathematically."},
            {"role": "user", "content": "What is supervised learning?"},
            {"role": "assistant", "content": "Supervised learning uses labeled training data. Each training example contains input features and a corresponding correct output. The algorithm learns a mapping from inputs to outputs. Regression and classification are two major supervised learning tasks."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a machine learning tutor."},
            {"role": "user", "content": "What is unsupervised learning?"},
            {"role": "assistant", "content": "Unsupervised learning works with data that does not contain labeled target outputs. The algorithm attempts to discover patterns or structures. Clustering and dimensionality reduction are common examples."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain machine learning with practical examples."},
            {"role": "user", "content": "What is the difference between regression and classification?"},
            {"role": "assistant", "content": "Regression predicts continuous numerical values, such as house prices or temperature. Classification predicts discrete categories, such as spam or not spam. The difference is the type of output being predicted."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an Andrew Ng-style machine learning instructor."},
            {"role": "user", "content": "What is linear regression?"},
            {"role": "assistant", "content": "Linear regression is a supervised learning algorithm that predicts a continuous output using a linear relationship between input features and the target. For one feature, the prediction is f_{w,b}(x) = wx + b, where w is the weight and b is the bias."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning with mathematical derivations."},
            {"role": "user", "content": "What are weights and bias in linear regression?"},
            {"role": "assistant", "content": "The weight w determines how strongly the input feature affects the prediction. The bias b shifts the prediction independently of the input. In f_{w,b}(x)=wx+b, changing w changes the slope, while changing b changes the intercept."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a machine learning instructor."},
            {"role": "user", "content": "What is a cost function?"},
            {"role": "assistant", "content": "A cost function measures how far a model's predictions are from the actual target values. For linear regression, the mean squared error cost is J(w,b) = (1/(2m)) sum from i=1 to m of (f_{w,b}(x^(i))-y^(i))^2. Training attempts to minimize this cost."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain machine learning optimization step by step."},
            {"role": "user", "content": "What is gradient descent?"},
            {"role": "assistant", "content": "Gradient descent is an optimization algorithm that updates model parameters in the direction that reduces the cost function. The update rule is w := w - alpha * dJ(w,b)/dw and b := b - alpha * dJ(w,b)/db, where alpha is the learning rate."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning from first principles."},
            {"role": "user", "content": "What happens if the learning rate is too high?"},
            {"role": "assistant", "content": "If the learning rate is too high, gradient descent may jump over the minimum instead of approaching it. The cost may oscillate or increase, and training may fail to converge. Reducing the learning rate can improve stability."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a machine learning tutor."},
            {"role": "user", "content": "What is feature scaling?"},
            {"role": "assistant", "content": "Feature scaling transforms numerical features into comparable ranges. Standardization commonly uses x_scaled = (x - mean) / standard_deviation. It can improve optimization speed when features have very different numerical scales."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain machine learning concepts with examples."},
            {"role": "user", "content": "What is overfitting?"},
            {"role": "assistant", "content": "Overfitting happens when a model learns the training data too closely, including noise, and performs poorly on unseen data. It can be reduced through regularization, more training data, simpler models, data augmentation and cross-validation."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an ML instructor."},
            {"role": "user", "content": "What is underfitting?"},
            {"role": "assistant", "content": "Underfitting occurs when a model is too simple to capture the important patterns in the data. It performs poorly on both training and test data. A more expressive model or better features may help."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning mathematics."},
            {"role": "user", "content": "What is logistic regression?"},
            {"role": "assistant", "content": "Logistic regression is a supervised classification algorithm. It computes a linear score z = w*x + b and applies the sigmoid function sigma(z) = 1/(1+e^(-z)) to produce a value between zero and one, which can represent a predicted probability for binary classification."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain logistic regression with mathematical examples."},
            {"role": "user", "content": "Why does sigmoid return 0.5 when z is zero?"},
            {"role": "assistant", "content": "The sigmoid function is sigma(z)=1/(1+e^(-z)). Substituting z=0 gives sigma(0)=1/(1+e^0)=1/(1+1)=0.5. This is a mathematical property of the sigmoid function and does not depend on the dataset."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a beginner-friendly AI tutor."},
            {"role": "user", "content": "What is the difference between linear and logistic regression?"},
            {"role": "assistant", "content": "Linear regression predicts continuous numerical values. Logistic regression predicts class probabilities, usually for classification. Linear regression uses a linear output, whereas logistic regression applies a sigmoid function to its linear score for binary classification."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a machine learning mentor."},
            {"role": "user", "content": "What is the train-test split?"},
            {"role": "assistant", "content": "A train-test split divides a dataset into training and testing portions. The model learns from the training data, while the test data evaluates performance on unseen examples. This helps identify whether the model generalizes beyond its training data."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach linear algebra for machine learning."},
            {"role": "user", "content": "How does matrix multiplication work?"},
            {"role": "assistant", "content": "Matrix multiplication combines rows of the first matrix with columns of the second matrix using dot products. If matrix A has shape (m, n) and matrix B has shape (n, p), the product AB has shape (m, p). The inner dimensions must match."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a linear algebra tutor."},
            {"role": "user", "content": "What is the transpose of a matrix?"},
            {"role": "assistant", "content": "The transpose of a matrix flips it over its main diagonal, turning rows into columns and columns into rows. If a matrix A has shape (3, 2), its transpose A^T has shape (2, 3). Transposes are frequently used in dot products and attention formulas."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain mathematics for AI engineers."},
            {"role": "user", "content": "What is the L2 norm of a vector?"},
            {"role": "assistant", "content": "The L2 norm, also called the Euclidean norm, measures the straight-line length of a vector from the origin. It is calculated as the square root of the sum of squared elements. For vector [3, 4], the L2 norm is sqrt(3^2 + 4^2) = 5."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach deep learning mathematics."},
            {"role": "user", "content": "What is the softmax function?"},
            {"role": "assistant", "content": "Softmax converts a vector of raw scores, called logits, into a probability distribution. It exponentiates each score and divides by the sum of all exponentiated scores. All output values fall between 0 and 1 and sum to 1, making softmax standard for multiclass classification."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain neural network loss functions clearly."},
            {"role": "user", "content": "What is cross-entropy loss?"},
            {"role": "assistant", "content": "Cross-entropy loss measures how far a model's predicted probability distribution is from the true label distribution. It heavily penalizes confident wrong predictions. Cross-entropy is the standard training loss for classification models and next-token prediction in language models."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a statistics and machine learning tutor."},
            {"role": "user", "content": "What is the difference between variance and standard deviation?"},
            {"role": "assistant", "content": "Variance measures the average squared distance of data points from the mean, while standard deviation is the square root of the variance. Standard deviation is expressed in the same units as the original data, making it easier to interpret."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python programming mentor."},
            {"role": "user", "content": "What is a set in Python?"},
            {"role": "assistant", "content": "A set is an unordered collection of unique elements defined with curly braces or set(). Duplicate values are automatically removed, and membership checks using 'in' are very fast on average. Sets are useful for deduplicating items and computing unions or intersections."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach clean Python practices."},
            {"role": "user", "content": "What is a context manager in Python?"},
            {"role": "assistant", "content": "A context manager manages setup and cleanup of resources automatically, usually via the 'with' statement. For example, with open('data.txt') as f guarantees the file is closed even if an error occurs inside the block."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI engineering Python mentor."},
            {"role": "user", "content": "Why do we use virtual environments in Python?"},
            {"role": "assistant", "content": "A virtual environment isolates a project's Python dependencies from the system Python and other projects. This prevents version conflicts when two projects require different versions of libraries like PyTorch or Transformers."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach modern Python development."},
            {"role": "user", "content": "What are type hints in Python?"},
            {"role": "assistant", "content": "Type hints annotate the expected types of variables, function parameters and return values, such as def add(a: int, b: int) -> int. Python does not enforce them at runtime by default, but they improve readability and enable static analysis and validation tools like Pydantic."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a backend AI engineer."},
            {"role": "user", "content": "What is Pydantic used for?"},
            {"role": "assistant", "content": "Pydantic is a Python library for data validation and settings management using Python type hints. FastAPI uses Pydantic models to validate incoming request payloads, parse types automatically and generate OpenAPI schemas."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach asynchronous Python programming."},
            {"role": "user", "content": "What do async and await do in Python?"},
            {"role": "assistant", "content": "async def defines a coroutine function, and await pauses that coroutine while waiting for an I/O operation such as a network request or database query. This allows an event loop to run other tasks concurrently instead of blocking."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a Python tutor."},
            {"role": "user", "content": "How does list slicing work in Python?"},
            {"role": "assistant", "content": "List slicing extracts a subsequence using the syntax items[start:stop:step]. The start index is inclusive, while the stop index is exclusive. For example, nums[1:4] returns elements at indices 1, 2 and 3, and nums[::-1] returns a reversed copy."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning evaluation."},
            {"role": "user", "content": "What is cross-validation?"},
            {"role": "assistant", "content": "Cross-validation evaluates a model across multiple subsets of the dataset. In k-fold cross-validation, data is split into k folds; the model trains on k-1 folds and evaluates on the remaining fold, repeating k times. Averaging the scores gives a more reliable performance estimate."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a machine learning instructor."},
            {"role": "user", "content": "What is the bias-variance tradeoff?"},
            {"role": "assistant", "content": "Bias is error from overly simple model assumptions, which causes underfitting. Variance is error from excessive sensitivity to training noise, which causes overfitting. Good models balance bias and variance so total error on unseen data is minimized."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach machine learning regularization."},
            {"role": "user", "content": "What is the difference between L1 and L2 regularization?"},
            {"role": "assistant", "content": "L1 regularization adds a penalty proportional to the absolute value of weights, which can drive unimportant weights to zero and produce sparse models. L2 regularization penalizes squared weights, shrinking them smoothly toward zero without eliminating them."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a deep learning mentor."},
            {"role": "user", "content": "What is dropout in neural networks?"},
            {"role": "assistant", "content": "Dropout randomly sets a fraction of neuron activations to zero during each training step. This prevents the network from relying too heavily on individual neurons and acts as regularization against overfitting. Dropout is turned off during inference."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach neural network training strategies."},
            {"role": "user", "content": "What is early stopping?"},
            {"role": "assistant", "content": "Early stopping monitors validation loss during training and stops training once validation performance stops improving for a set number of checks. This helps prevent overfitting and avoids wasting compute."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain classification metrics clearly."},
            {"role": "user", "content": "What is ROC-AUC?"},
            {"role": "assistant", "content": "ROC-AUC is the area under the Receiver Operating Characteristic curve, which plots the true positive rate against the false positive rate across classification thresholds. A score of 0.5 represents random guessing, while 1.0 indicates perfect class separation."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a classical machine learning tutor."},
            {"role": "user", "content": "What is a random forest?"},
            {"role": "assistant", "content": "A random forest is an ensemble model that trains many decision trees on random subsets of training data and features, then combines their predictions by voting or averaging. Averaging multiple diverse trees reduces variance and overfitting compared to a single tree."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach deep learning optimization."},
            {"role": "user", "content": "What is a learning rate scheduler?"},
            {"role": "assistant", "content": "A learning rate scheduler adjusts the learning rate dynamically during training instead of keeping it constant. Common schedules include warmup followed by cosine decay or linear decay, helping training start stably and converge smoothly."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a deep learning engineer."},
            {"role": "user", "content": "What is gradient clipping?"},
            {"role": "assistant", "content": "Gradient clipping limits the maximum norm or value of gradients before the optimizer updates model weights. It prevents exploding gradients from destabilizing training, especially in deep networks and large language models."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain Transformer architectures."},
            {"role": "user", "content": "Why do Transformers use layer normalization?"},
            {"role": "assistant", "content": "Layer normalization normalizes activations across the feature dimension for each individual token independently of batch size. This stabilizes hidden state magnitudes across deep Transformer layers and works consistently for variable sequence lengths and small batches."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an LLM fine-tuning instructor."},
            {"role": "user", "content": "What is LoRA fine-tuning?"},
            {"role": "assistant", "content": "LoRA stands for Low-Rank Adaptation. Instead of updating all weights of a pretrained model, it freezes the base weights and trains small low-rank adapter matrices added to target linear layers. This dramatically reduces GPU memory and storage requirements."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach LLM fine-tuning concepts."},
            {"role": "user", "content": "What does the rank r mean in LoRA?"},
            {"role": "assistant", "content": "In LoRA, the rank r sets the inner dimension of the two low-rank matrices A and B used to approximate a weight update. A smaller r uses fewer trainable parameters and less memory, while a larger r increases adapter capacity at higher compute cost."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an LLM systems engineer."},
            {"role": "user", "content": "What is model quantization?"},
            {"role": "assistant", "content": "Quantization reduces the numerical precision of model weights or activations, for example from 16-bit floating point to 8-bit or 4-bit integers. This lowers memory usage and speeds up inference, often with minimal loss in accuracy."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLM decoding and inference."},
            {"role": "user", "content": "What does temperature control during LLM generation?"},
            {"role": "assistant", "content": "Temperature scales the logits before softmax during token sampling. Low temperatures near 0 make predictions more deterministic and focused on high-probability tokens, while higher temperatures flatten the distribution and increase diversity and randomness."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach LLM inference parameters."},
            {"role": "user", "content": "What is top-p sampling?"},
            {"role": "assistant", "content": "Top-p sampling, or nucleus sampling, sorts candidate tokens by probability and keeps only the smallest set whose cumulative probability reaches p, such as 0.9. The model then samples from that subset, filtering out unlikely tail tokens while adapting to context."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLM internals."},
            {"role": "user", "content": "What is the KV cache in Transformer inference?"},
            {"role": "assistant", "content": "The KV cache stores the key and value vectors computed for previously processed tokens during autoregressive generation. Instead of recomputing attention keys and values for the entire prompt at every new token, the model reuses cached tensors to make generation much faster."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an LLM application mentor."},
            {"role": "user", "content": "What is a context window in an LLM?"},
            {"role": "assistant", "content": "A context window is the maximum number of tokens an LLM can process at once, including system instructions, conversation history, retrieved documents and generated output. Inputs exceeding the context window must be truncated, summarized or retrieved selectively."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach prompt engineering."},
            {"role": "user", "content": "What is the difference between zero-shot and few-shot prompting?"},
            {"role": "assistant", "content": "Zero-shot prompting asks the model to perform a task with instructions alone and no examples. Few-shot prompting includes a few input-output examples in the prompt to demonstrate the desired format, style or reasoning pattern."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You explain LLM behavior and reliability."},
            {"role": "user", "content": "What is hallucination in large language models?"},
            {"role": "assistant", "content": "Hallucination occurs when an LLM generates fluent, confident text that is factually incorrect, fabricated or unsupported by the provided context. Grounding answers with RAG, lowering temperature and verifying citations help reduce hallucinations."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach production RAG engineering."},
            {"role": "user", "content": "Why do we use chunk overlap in RAG?"},
            {"role": "assistant", "content": "Chunk overlap repeats a small number of tokens or characters between adjacent text chunks. This prevents sentences or ideas split across chunk boundaries from losing surrounding context during retrieval."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are a vector search engineer."},
            {"role": "user", "content": "What is metadata filtering in a vector database?"},
            {"role": "assistant", "content": "Metadata filtering restricts vector similarity search using structured attributes such as document source, date, author or access permissions. Combining metadata filters with semantic search improves precision and enforces data boundaries."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You are an AI agents developer."},
            {"role": "user", "content": "What is function calling in LLMs?"},
            {"role": "assistant", "content": "Function calling allows an LLM to emit structured arguments for predefined tools, such as database queries, calculators or APIs, instead of answering solely from memory. The application executes the tool and feeds the result back to the model to form the final response."}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "You teach AI deployment and MLOps."},
            {"role": "user", "content": "Why do AI engineers use Docker?"},
            {"role": "assistant", "content": "Docker packages an application, its Python runtime, system libraries and dependencies into a portable container image. This ensures an AI service behaves consistently across local development, testing and cloud production servers."}
        ]
    }
]


def _build_message_row(system: str, user: str, assistant: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


_seen_questions = {item["messages"][1]["content"].strip().lower() for item in data}
for _module in TOPIC_MODULES:
    for _system, _user, _assistant in _module.ENTRIES:
        _key = _user.strip().lower()
        if _key not in _seen_questions:
            _seen_questions.add(_key)
            data.append(_build_message_row(_system, _user, _assistant))

dataset = Dataset.from_list(data)
