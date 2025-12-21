import os
from src.document_processing.legacy_processor import DocumentProcessor
from src.vector_search import VectorStoreManager
from src.llm.car_detector import CarDetector


def process_manuals():
    """Process all car manuals and create vector stores."""
    
    print("=" * 60)
    print("Car Manual Processing Script")
    print("=" * 60)
    
    # Initialize components
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    vector_manager = VectorStoreManager()
    car_detector = CarDetector()
    
    # Define manuals to process
    manuals_dir = "src/data/manuals"
    
    manuals = [
        {
            "file": "mg_astor.pdf",
            "model_key": "mg_astor",
            "model_name": "MG Astor"
        },
        {
            "file": "tata_tiago.pdf",
            "model_key": "tata_tiago",
            "model_name": "Tata Tiago"
        }
    ]
    
    # Process each manual
    for manual in manuals:
        print(f"\n📄 Processing {manual['model_name']}...")
        
        pdf_path = os.path.join(manuals_dir, manual['file'])
        
        # Check if file exists
        if not os.path.exists(pdf_path):
            print(f"   ⚠️  Warning: {pdf_path} not found. Skipping.")
            continue
        
        try:
            # Extract and chunk documents
            print(f"   → Extracting text from PDF...")
            documents = processor.process_manual(
                pdf_path=pdf_path,
                car_model=manual['model_name']
            )
            
            # Get statistics
            stats = processor.get_document_stats(documents)
            print(f"   → Created {stats['total_chunks']} chunks from {stats['total_pages']} pages")
            print(f"   → Average chunk size: {stats['avg_chunk_size']} characters")
            
            # Create vector store
            print(f"   → Creating vector embeddings...")
            vector_store = vector_manager.create_vector_store(
                documents=documents,
                car_model=manual['model_key']
            )
            
            # Save to disk
            print(f"   → Saving vector store...")
            vector_manager.save_vector_store(manual['model_key'])
            
            # Verify
            store_stats = vector_manager.get_store_stats(manual['model_key'])
            print(f"   ✓ Successfully processed {manual['model_name']}")
            print(f"     - Vectors: {store_stats['document_count']}")
            print(f"     - Dimensions: {store_stats['embedding_dimension']}")
            
        except Exception as e:
            print(f"   ✗ Error processing {manual['model_name']}: {str(e)}")
            continue
    
    print("\n" + "=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print("\nYou can now run the application with:")
    print("  streamlit run app.py")
    print()


if __name__ == "__main__":
    process_manuals()
