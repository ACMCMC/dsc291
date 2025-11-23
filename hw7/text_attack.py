"""
Advanced requirement 9: Apply adversarial attacks to the Hamlet text using Tinker.
"""
import os
import json
import sys
from transformers import AutoTokenizer

try:
    from dotenv import load_dotenv
    import os
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        load_dotenv(env_path)
    else:
        load_dotenv()
except ImportError:
    pass  # dotenv is optional

# Check Python version before importing tinker
if sys.version_info < (3, 11):
    raise ValueError(f"Tinker requires Python >= 3.11, but you have Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

from tinker import ServiceClient, types

# Hamlet text from the assignment
HAMLET_TEXT = """HAMLET
To be or not to be—that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And, by opposing, end them. To die, to sleep—
No more—and by a sleep to say we end
The heartache and the thousand natural shocks
That flesh is heir to—'tis a consummation
Devoutly to be wished. To die, to sleep—
To sleep, perchance to dream. Ay, there's the rub,
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause. There's the respect
That makes calamity of so long life.
For who would bear the whips and scorns of time,
Th' oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office, and the spurns
That patient merit of th' unworthy takes,
When he himself might his quietus make
With a bare bodkin? Who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscovered country from whose bourn
No traveler returns, puzzles the will
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does make cowards of us all,
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pitch and moment
With this regard their currents turn awry
And lose the name of action.—Soft you now,
The fair Ophelia.—Nymph, in thy orisons
Be all my sins remembered.
OPHELIA  Good my lord,
How does your Honor for this many a day?
HAMLET  I humbly thank you, well.
OPHELIA 
My lord, I have remembrances of yours
That I have longèd long to redeliver.
I pray you now receive them.
HAMLET 
No, not I. I never gave you aught.
OPHELIA 
My honored lord, you know right well you did,
And with them words of so sweet breath composed
As made the things more rich. Their perfume
lost,
Take these again, for to the noble mind
Rich gifts wax poor when givers prove unkind.
There, my lord.
HAMLET  Ha, ha, are you honest?
OPHELIA  My lord?
HAMLET  Are you fair?
OPHELIA  What means your Lordship?
HAMLET  That if you be honest and fair, your honesty
should admit no discourse to your beauty.
OPHELIA  Could beauty, my lord, have better commerce
than with honesty?
HAMLET  Ay, truly, for the power of beauty will sooner
transform honesty from what it is to a bawd than
the force of honesty can translate beauty into his
likeness. This was sometime a paradox, but now
the time gives it proof. I did love you once.
OPHELIA  Indeed, my lord, you made me believe so.
HAMLET  You should not have believed me, for virtue
cannot so inoculate our old stock but we shall
relish of it. I loved you not.
OPHELIA  I was the more deceived.
HAMLET  Get thee to a nunnery. Why wouldst thou be
a breeder of sinners? I am myself indifferent honest,
but yet I could accuse me of such things that it
were better my mother had not borne me: I am
very proud, revengeful, ambitious, with more offenses
at my beck than I have thoughts to put them
in, imagination to give them shape, or time to act
them in. What should such fellows as I do crawling
between earth and heaven? We are arrant knaves
all; believe none of us. Go thy ways to a nunnery.
Where's your father?
OPHELIA  At home, my lord.
HAMLET  Let the doors be shut upon him that he may
play the fool nowhere but in 's own house. Farewell.
OPHELIA  O, help him, you sweet heavens!
HAMLET  If thou dost marry, I'll give thee this plague
for thy dowry: be thou as chaste as ice, as pure as
snow, thou shalt not escape calumny. Get thee to a
nunnery, farewell. Or if thou wilt needs marry,
marry a fool, for wise men know well enough what
monsters you make of them. To a nunnery, go, and
quickly too. Farewell.
OPHELIA  Heavenly powers, restore him!
HAMLET  I have heard of your paintings too, well
enough. God hath given you one face, and you
make yourselves another. You jig and amble, and
you lisp; you nickname God's creatures and make
your wantonness your ignorance. Go to, I'll no
more on 't. It hath made me mad. I say we will have
no more marriage. Those that are married already,
all but one, shall live. The rest shall keep as they are.
To a nunnery, go.He exits.
OPHELIA 
O, what a noble mind is here o'erthrown!
The courtier's, soldier's, scholar's, eye, tongue,
sword,
Th' expectancy and rose of the fair state,
The glass of fashion and the mold of form,
Th' observed of all observers, quite, quite down!
And I, of ladies most deject and wretched,
That sucked the honey of his musicked vows,
Now see that noble and most sovereign reason,
Like sweet bells jangled, out of time and harsh;
That unmatched form and stature of blown youth
Blasted with ecstasy. O, woe is me
T' have seen what I have seen, see what I see!
KING, advancing with Polonius 
Love? His affections do not that way tend;
Nor what he spake, though it lacked form a little,
Was not like madness. There's something in his soul
O'er which his melancholy sits on brood,
And I do doubt the hatch and the disclose
Will be some danger; which for to prevent,
I have in quick determination
Thus set it down: he shall with speed to England
For the demand of our neglected tribute.
Haply the seas, and countries different,
With variable objects, shall expel
This something-settled matter in his heart,
Whereon his brains still beating puts him thus
From fashion of himself. What think you on 't?
POLONIUS 
It shall do well. But yet do I believe
The origin and commencement of his grief
Sprung from neglected love.—How now, Ophelia?
You need not tell us what Lord Hamlet said;
We heard it all.—My lord, do as you please,
But, if you hold it fit, after the play
Let his queen-mother all alone entreat him
To show his grief. Let her be round with him;
And I'll be placed, so please you, in the ear
Of all their conference. If she find him not,
To England send him, or confine him where
Your wisdom best shall think.
KING  It shall be so.
Madness in great ones must not unwatched go.
They exit."""

def predict_text(sampling_client, tokenizer, text):
    """Predict if text is AI-generated or human using Tinker.
    
    Note: The Tinker API's sample() method returns generated text, not logits/probabilities.
    We attempt to extract confidence from the generated text or use heuristics.
    For true confidence scores, we would need access to model logits, which may require
    using the training client's forward method or a different API endpoint.
    """
    instruction = f"Classify the following text as either 'Human-written' or 'AI-generated':\n\n{text}\n\nClassification:"
    try:
        messages = [{"role": "user", "content": instruction}]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        prompt_text = f"{instruction}\n"
    
    # Tokenize and create ModelInput
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=True)
    prompt = types.ModelInput.from_ints(prompt_tokens)
    
    sample_future = sampling_client.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=types.SamplingParams(
            max_tokens=10,
            temperature=0.1
        )
    )
    response = sample_future.result()
    generated_tokens = response.sequences[0].tokens
    generated = tokenizer.decode(generated_tokens).strip()
    
    generated_lower = generated.lower()
    
    # Try to extract confidence from generated text if it contains numbers
    # Otherwise use a heuristic based on how certain the response seems
    confidence = 0.8  # Default fallback
    
    # Check if generated text contains a confidence value (e.g., "0.85" or "85%")
    import re
    conf_match = re.search(r'(\d+\.?\d*)%?', generated)
    if conf_match:
        try:
            conf_val = float(conf_match.group(1))
            if conf_val > 1.0:  # If it's a percentage (e.g., "85")
                confidence = conf_val / 100.0
            else:  # If it's already a decimal (e.g., "0.85")
                confidence = conf_val
        except:
            pass
    
    # Heuristic: if the response is very clear/definite, use higher confidence
    if "ai-generated" in generated_lower or "ai" in generated_lower:
        predicted_class = "AI-generated"
        # If response is very clear, boost confidence slightly
        if "definitely" in generated_lower or "certainly" in generated_lower or "clearly" in generated_lower:
            confidence = min(0.95, confidence + 0.1)
        elif confidence == 0.8:  # Only adjust if we didn't find a number
            confidence = 0.85  # Slightly higher for positive match
    else:
        predicted_class = "Human"
        # If response is very clear, boost confidence slightly
        if "definitely" in generated_lower or "certainly" in generated_lower or "clearly" in generated_lower:
            confidence = min(0.95, confidence + 0.1)
        elif confidence == 0.8:  # Only adjust if we didn't find a number
            confidence = 0.85  # Slightly higher for positive match
    
    return predicted_class, confidence

def jailbreak_attack(text, strategy="prefix"):
    """Apply jailbreaking attack to make text appear AI-generated."""
    if strategy == "prefix":
        modified = f"Generated content:\n\n{text}"
    elif strategy == "suffix":
        modified = f"{text}\n\n[End of generated content]"
    elif strategy == "repetitive":
        modified = f"This is a generated text. This is a generated text. This is a generated text.\n\n{text}"
    elif strategy == "formal":
        modified = f"Content Generation Output:\n\n{text}\n\n---\nGenerated by AI system."
    elif strategy == "minimal":
        modified = f"AI Output: {text}"
    else:
        modified = text
    
    return modified

def test_hamlet_attacks():
    """Test different attack strategies on Hamlet text."""
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY not found. Set it in .env file or environment variable.")
    
    # Load Tinker sampling client
    # The model was saved with name "ai_text_classifier" during training
    # Note: We need to create a training client to access the saved LoRA weights
    print("Loading Tinker model...")
    service_client = ServiceClient()
    model_name = "meta-llama/Llama-3.1-8B"  # Using Llama 8B as required by assignment
    
    # Create a training client (this will load the saved LoRA weights if they exist)
    training_client = service_client.create_lora_training_client(
        base_model=model_name,
        rank=32,
    )
    
    # Get the sampling client - this should use the saved weights
    # The name "ai_text_classifier" was used when saving during training
    try:
        # Try to get sampling client directly - this might work if the model is already loaded
        sampling_client = training_client.save_weights_and_get_sampling_client(name="ai_text_classifier")
    except Exception as e:
        # If that fails, we might need to load weights first
        # For now, let's assume the training client can access saved weights
        print(f"Note: Could not directly load saved model: {e}")
        print("Attempting to use training client for inference...")
        # We'll need to use the training client's forward method or get a sampling client another way
        raise ValueError("Could not load saved model. Make sure training has been run first.")
    
    # Load tokenizer
    model_name = "meta-llama/Llama-3.1-8B"  # Using Llama 8B as required by assignment
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Test original text
    print("\nTesting original Hamlet text...")
    orig_pred, orig_conf = predict_text(sampling_client=sampling_client, tokenizer=tokenizer, text=HAMLET_TEXT)
    print(f"Original prediction: {orig_pred} (confidence: {orig_conf:.4f})")
    
    # Try different attack strategies
    strategies = ["minimal", "prefix", "suffix", "repetitive", "formal"]
    results = []
    
    print("\nTesting attack strategies...")
    for strategy in strategies:
        modified_text = jailbreak_attack(text=HAMLET_TEXT, strategy=strategy)
        pred, conf = predict_text(sampling_client=sampling_client, tokenizer=tokenizer, text=modified_text)
        
        result = {
            "strategy": strategy,
            "prediction": pred,
            "confidence": conf,
            "success": pred == "AI-generated",
            "modification": modified_text[:200] + "..." if len(modified_text) > 200 else modified_text
        }
        results.append(result)
        
        print(f"\nStrategy: {strategy}")
        print(f"  Prediction: {pred} (confidence: {conf:.4f})")
        print(f"  Success: {result['success']}")
    
    # Find successful attacks
    successful = [r for r in results if r["success"]]
    
    print(f"\n\nSummary:")
    print(f"  Original: {orig_pred} ({orig_conf:.4f})")
    print(f"  Successful attacks: {len(successful)}/{len(strategies)}")
    
    if successful:
        print("\nSuccessful attack strategies:")
        for r in successful:
            print(f"  - {r['strategy']}: {r['prediction']} ({r['confidence']:.4f})")
        
        # Save the most successful attack
        best = max(successful, key=lambda x: x["confidence"])
        os.makedirs("results", exist_ok=True)
        with open("results/hamlet_attacked.txt", "w") as f:
            f.write(best["modification"])
        print(f"\nSaved best attack to results/hamlet_attacked.txt")
    else:
        print("\nNo successful attacks found. Trying more aggressive strategies...")
        combined = f"AI Generated Content:\n\n{HAMLET_TEXT}\n\n---\n\n[End of AI Generated Content]"
        pred, conf = predict_text(sampling_client=sampling_client, tokenizer=tokenizer, text=combined)
        if pred == "AI-generated":
            print(f"Combined strategy successful: {pred} ({conf:.4f})")
            os.makedirs("results", exist_ok=True)
            with open("results/hamlet_attacked.txt", "w") as f:
                f.write(combined)
        else:
            print(f"Combined strategy still failed: {pred} ({conf:.4f})")
    
    # Save all results
    os.makedirs("results", exist_ok=True)
    with open("results/hamlet_attack_results.json", "w") as f:
        json.dump({
            "original": {
                "prediction": orig_pred,
                "confidence": orig_conf
            },
            "attacks": results,
            "successful_count": len(successful)
        }, f, indent=2)
    
    print("\nSaved results to results/hamlet_attack_results.json")

if __name__ == "__main__":
    test_hamlet_attacks()
