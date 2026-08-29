/**
 * LoadingSpinner component. Animated spinner for loading states.
 */
export default function LoadingSpinner() {
  return (
    <div className="spinner" role="status" aria-label="Loading">
      <div className="spinner-ring" />
    </div>
  );
}
