// Simple test script to verify backend /ask endpoint
const testBackend = async () => {
    try {
        console.log('Testing backend /ask endpoint...');

        const response = await fetch('http://127.0.0.1:8000/ask', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: 'What are some good sofa options for a living room?',
                conversation_history: [],
                session_id: 'test_session_123'
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        console.log('✅ Backend response received:');
        console.log('Answer:', data.answer);
        console.log('Citations:', data.citations?.length || 0);
        console.log('Timings:', data.timings);
        console.log('Quality metrics:', data.quality_metrics);

        return true;
    } catch (error) {
        console.error('❌ Backend test failed:', error.message);
        return false;
    }
};

// Run the test
testBackend().then(success => {
    if (success) {
        console.log('\n🎉 Backend integration test passed!');
        console.log('You can now start the frontend with: npm start');
    } else {
        console.log('\n💥 Backend integration test failed!');
        console.log('Make sure the backend is running on http://127.0.0.1:8000');
    }
});
