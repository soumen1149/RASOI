from ultralytics import YOLO
from custom_loss_fn import V8HierarchicalDetectionLoss
from ultralytics.utils.torch_utils import unwrap_model
from validate import get_hierarchical_validator

import config as conf

def main():
    device = conf.device
    print(f"Using device: {device}")
    
    model = YOLO(conf.base_model_path)
    
    def on_train_start(trainer):
        """Replace standard loss with hierarchical version."""
        print("\n" + "="*70)
        print("INJECTING HIERARCHICAL LOSS (Version 2)")
        print("="*70)

        model_unwrapped = unwrap_model(trainer.model)
        # Verify model configuration
        model_nc = model_unwrapped.nc
        if model_nc != conf.num_nodes:
            print("Configuration issue. ")
            raise ValueError(f"Model configuration mismatch: {model_nc} != {conf.num_nodes}")

        try:
            model_unwrapped.criterion = V8HierarchicalDetectionLoss(
                model=model_unwrapped,
                device=conf.device,
                hierarchy_path=conf.hierarchy_path,
                num_nodes=conf.num_nodes,
                leaf_nodes=conf.leaf_nodes,
                alpha=conf.alpha,
                tal_topk=conf.tal_topk,
                tal_topk2=None
            )
        except Exception as e:
            print(f"❌ ERROR: Failed to initialize hierarchical loss")
            print(f"   {e}")
            print("="*70 + "\n")
            raise
    
        # Replace validator to filter leaf classes only
        #print("Setting up hierarchical validator...")
        #trainer.validator = get_hierarchical_validator(trainer)
    
    def on_train_epoch_start(trainer):
        """
        Step the curriculum scheduler at the start of each epoch
        """
        criterion = unwrap_model(trainer.model).criterion
        if hasattr(criterion, 'hierarchical_cls_loss'):
            criterion.hierarchical_cls_loss.update_epoch(
                trainer.epoch,
                trainer.epochs - 20
            )
    
    def on_train_epoch_end(trainer):
        criterion = unwrap_model(trainer.model).criterion
        if hasattr(criterion, 'hierarchical_cls_loss'):
            criterion.hierarchical_cls_loss.update_epoch(
                current_epoch=trainer.epoch,
                total_epochs=trainer.epochs - 20
            )
            criterion.hierarchical_cls_loss.update_alpha(trainer.epoch, trainer.epochs)
    
    # Add callback
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    #model.add_callback("on_train_epoch_start", on_train_epoch_start)
    
    print("\nStarting training...\n")
    model.train(data=conf.data_path, 
            epochs=conf.epochs,
            batch=conf.batch,
            imgsz=conf.imgsz,
            patience=conf.early_stop_patience,
            freeze=10
            )
    

if __name__ == "__main__":
    try:
        main()
        print("Model training completed successfully")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)