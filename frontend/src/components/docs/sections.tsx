import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { Note, P, SubHeading, Table, Terms } from './elements'
import {
  BeforeAfter,
  Checklist,
  Faq,
  FileList,
  Glossary,
  InOut,
  PullBack,
  Questions,
  Scale,
  SplitBar,
  Stops,
  Timeline,
  TwoSides,
} from './visuals'

export type DocsSection = { id: string; title: string; content: ReactNode }

/** The text of the docs page, in reading order. The side menu is built from this list. */
export const docsSections: DocsSection[] = [
  {
    id: 'what-is-evindra',
    title: 'What Evindra does',
    content: (
      <>
        <P>
          Before you can train a machine learning model, your data has to be cleaned, split and turned into numbers.
          It takes a long time, and small mistakes can make a model look much better than it really is.
        </P>
        <P>Evindra does that work for you and explains every choice it makes.</P>
        <InOut
          input="your-messy-file.csv"
          steps={['Asks a few questions', 'Cleans and splits', 'Waits for your approval']}
          outputs={['Training file', 'Test file', 'Saved steps', 'Trained model', 'Model ranking', 'Report']}
        />
        <P>
          It works on three kinds of problem: predicting a category, such as whether a loan will be repaid, predicting
          a number, such as the price of a house, and finding groups, such as similar customers.
        </P>
      </>
    ),
  },
  {
    id: 'prepare-your-file',
    title: 'Prepare your file',
    content: (
      <>
        <P>Your data can be messy. The file itself only needs to follow a few rules.</P>
        <Checklist
          items={[
            ['It is a CSV', 'Excel files are not supported yet, but you can save them as CSV.'],
            ['It has up to 2 lakh rows', 'That is 200,000.'],
            ['The first row has column names', 'Clear names like customer_age help more than names like col_7.'],
            ['Each row is one example', 'Such as one customer, one loan or one house.'],
            ['One column holds the answer', 'It is what you want to predict, already known for past examples.'],
          ]}
        />
        <P>You don't need to fix blanks, spelling or repeated rows first. That is Evindra's job.</P>
      </>
    ),
  },
  {
    id: 'questions',
    title: 'The questions we ask',
    content: (
      <>
        <P>A few answers tell Evindra what you are trying to do. If you aren't sure, leave the default.</P>
        <Questions
          items={[
            {
              ask: 'What is the data about?',
              why: 'Say what each row is, what you want to predict, and any units or oddities.',
              answers: ['A few sentences', 'Or leave it empty'],
            },
            {
              ask: 'Which column do you want to predict?',
              why: 'This is called the target. If you don’t know, AI suggests the three most likely columns with reasons, and you pick.',
              answers: ['A column name', 'I don’t know, suggest one'],
            },
            {
              ask: 'What kind of problem is it?',
              why: 'Evindra can work this out from the target.',
              answers: ['A category', 'A number', 'Find groups instead'],
            },
            {
              ask: 'Should any columns be left out?',
              why: 'IDs, row numbers and anything else a model shouldn’t learn from.',
              answers: ['Any columns you pick', 'None'],
            },
            {
              ask: 'How should we split the data?',
              why: 'Automatic is usually right. Choose time to predict the future from the past, or group if the same person appears in many rows.',
              answers: ['Automatic', 'Random', 'Balanced', 'By time', 'By group'],
            },
            {
              ask: 'How much goes to the test set?',
              why: 'These rows are kept aside to check the model fairly.',
              answers: ['20%, or your own number'],
            },
            {
              ask: 'Do you already have a kind of model in mind?',
              why: 'All suitable models are compared either way. The results also name the best one of the kind you pick.',
              answers: ['Linear', 'Tree-based', 'Not sure'],
            },
            {
              ask: 'What is worse?',
              why: 'For illness, a miss is worse. For spam, a false alarm is worse. This decides how models are scored.',
              answers: ['A miss', 'A false alarm', 'No preference'],
            },
          ]}
        />
      </>
    ),
  },
  {
    id: 'what-happens',
    title: 'What happens to your data',
    content: (
      <>
        <P>Every file goes through the same six steps, always in this order.</P>
        <Timeline
          items={[
            {
              title: 'Understand',
              body: 'Reads the column names and types, and writes a short description you can correct.',
            },
            {
              title: 'Check',
              body: 'Looks for missing values, repeated rows, impossible values, mixed spellings and columns that give away the answer.',
            },
            { title: 'Clean', body: 'Fixes only what is plainly wrong.', change: 'Changes your data: mistakes only' },
            { title: 'Split', body: 'Divides the rows into a training set and a test set, then locks the test set.' },
            {
              title: 'Prepare',
              body: 'Fills blanks, turns words into numbers and handles extreme values. Everything is learned from the training set.',
              change: 'Changes your data: both sets, in the same way',
            },
            {
              title: 'Rank',
              body: 'Compares models on the training set, then scores the recommended ones once on the test set.',
            },
          ]}
        />

        <P>
          While this runs, open the live logs from your dataset's page. They show what the AI looks at, what it chooses
          and why, and how each model scores.
        </P>

        <SubHeading>What cleaning looks like</SubHeading>
        <BeforeAfter
          items={[
            { problem: 'Repeated row', before: 'L-103, L-103', after: 'L-103' },
            { problem: 'Impossible value', before: 'Age 290', after: 'Blank, filled in later' },
            { problem: 'Mixed spelling', before: 'pune, Pune, PUNE', after: 'Pune, Pune, Pune' },
            { problem: 'Mixed dates', before: '05 Jan 2025, 2025-01-05', after: '2025-01-05, 2025-01-05' },
          ]}
        />

        <SubHeading>Why the split comes before the preparing</SubHeading>
        <SplitBar />
        <P>
          Imagine filling blank ages with the average age. If that average includes the test rows, the training data
          already knows something about the test. The model then scores well here and disappoints in real use. This is
          called leakage, and splitting first prevents it.
        </P>
      </>
    ),
  },
  {
    id: 'how-choices-are-made',
    title: 'How each choice is made',
    content: (
      <>
        <P>
          Rules decide first. If no rule fits, or two rules disagree, AI picks one option from a fixed list. If AI is
          unsure or unavailable, the standard rule is used, so your job always finishes. These are the main rules.
        </P>

        <SubHeading>Blanks in number columns</SubHeading>
        <Scale
          ranges={[
            {
              upTo: 5,
              label: 'Under 5%',
              action: 'Fill with the median if the values are uneven, or the mean if they are balanced.',
            },
            {
              upTo: 40,
              label: '5% to 40%',
              action: 'Fill the same way, and add a column that marks which values were missing.',
            },
            { upTo: 60, label: '40% to 60%', action: 'No fixed rule, so AI chooses.' },
            {
              upTo: 100,
              label: 'Over 60%',
              action: 'Remove the column before the split. The plan tells you which ones.',
            },
          ]}
        />

        <SubHeading>Blanks in word columns</SubHeading>
        <P>
          Under 5% missing, Evindra fills the blanks with the most common value. From 5% up, it fills them with a new
          value, “Unknown”.
        </P>

        <SubHeading>Turning words into numbers</SubHeading>
        <Table
          head={['The column has', 'What we do', 'Example']}
          rows={[
            ['Two values', 'Use 0 and 1.', 'No becomes 0, Yes becomes 1'],
            ['A natural order', 'Use numbers in that order.', 'Small, medium, large become 0, 1, 2'],
            ['Up to 10 values', 'Make one yes-or-no column for each value.', 'City becomes city_Pune, city_Surat and so on'],
            [
              '11 to 50 values',
              'Group the rare ones first, or use how often each value appears.',
              'Rarely seen cities become “Other”',
            ],
            ['Over 50 values', 'Use how often each value appears.', 'A pincode in 3% of rows becomes 0.03'],
          ]}
        />

        <SubHeading>Extreme values</SubHeading>
        <PullBack />
        <P>
          Values far outside the normal range can be pulled back to a limit learned from the training set, or a long tail
          is made shorter. This is only done for linear models, because tree models don’t need it. If a value may be real,
          such as a very high income, AI decides whether to keep it and marks the choice for your review.
        </P>

        <SubHeading>Columns that don't help</SubHeading>
        <P>Evindra suggests dropping these. The reason is always shown.</P>
        <ul className="mt-4 grid max-w-[44rem] list-disc gap-2 pl-5 text-soft marker:text-muted">
          <li>Every value is the same, such as “India” in every row.</li>
          <li>It nearly copies another column, such as height in cm and height in inches.</li>
          <li>It has no link to what you predict, such as a random reference number.</li>
        </ul>
      </>
    ),
  },
  {
    id: 'where-you-approve',
    title: 'Where you approve',
    content: (
      <>
        <P>Evindra stops three times and waits for you.</P>
        <Stops
          items={[
            {
              title: 'The goal',
              see: 'You see the column to predict and the kind of problem.',
              act: 'Confirm or change them. Evindra never picks the target by itself.',
            },
            {
              title: 'The plan',
              see: 'You see columns that look like IDs or may give away the answer, the split, and how models are scored.',
              act: 'Confirm or edit the plan.',
            },
            {
              title: 'The results',
              see: 'You see every decision with its reason. Choices made by AI are marked.',
              act: 'Accept them, or change some and run again.',
            },
          ]}
        />
        <P>In between, it may ask one short question, about a new column or a score that fits better.</P>
        <SubHeading>Changing a decision</SubHeading>
        <P>
          You can change any decision, such as using the mean instead of the median for one column, and run again. The
          same rows stay in the training and test sets, so you can compare the two results fairly.
        </P>
      </>
    ),
  },
  {
    id: 'model-scores',
    title: 'Models and scores',
    content: (
      <>
        <P>Evindra compares well-known models and shows the best five. These are some of them.</P>
        <Terms
          items={[
            [
              'Logistic or linear regression',
              'Gives each column a weight and adds them up. Good when you want a simple model that is easy to explain.',
            ],
            [
              'Random forest',
              'Asks many decision trees and combines their answers. Good when columns affect each other in complex ways.',
            ],
            [
              'Gradient boosting',
              'Builds trees one by one, each fixing earlier mistakes. Often scores well on table data.',
            ],
            ['Simple guess', 'Always gives the most common or average answer. It is only there as the score to beat.'],
          ]}
        />
        <P>If a model barely beats the simple guess, your data may not hold a strong enough pattern.</P>
        <SubHeading>Which score is used</SubHeading>
        <P>The right score depends on your problem.</P>
        <Table
          head={['Your situation', 'Example', 'Score we use']}
          rows={[
            ['Missing a real case is worse', 'Finding an illness', 'F2'],
            ['A false alarm is worse', 'Filtering spam', 'Precision'],
            ['One category is rare, no preference', 'Fraud in 1% of payments', 'Average precision'],
            ['Categories are balanced', 'Half yes, half no', 'ROC AUC'],
            ['More than two categories', 'Low, medium or high risk', 'Macro-F1'],
            ['Predicting a number', 'House prices', 'RMSE, or average error (MAE) when there are extreme values'],
          ]}
        />
        <P>
          The results also show the range to try for each setting of the best model, if you want to improve it yourself. Models are ranked on the training set only. The test set is used once, at the very end, so the final score is
          an honest one.
        </P>
      </>
    ),
  },
  {
    id: 'your-files',
    title: 'The files you get',
    content: (
      <>
        <FileList
          items={[
            ['Training file', 'csv', 'final_train.csv. Use it to train a model. Evindra makes it for the best model it found.'],
            ['Test file', 'csv', 'final_test.csv. Use it to check your model at the end. Don’t train on it.'],
            ['Saved steps', 'joblib', 'pipeline.joblib. The exact preparation steps, for Python, to repeat on new data.'],
            ['Trained model', 'joblib', 'model.joblib. The recommended model, already trained and ready to use in Python.'],
            ['Column list', 'json', 'schema.json. Every column, its type and its order.'],
            ['Report', 'report', 'Each decision, its reason, who made it, any warnings, and the model ranking.'],
          ]}
        />
        <P>
          The download also has a folder called other files. It holds the same rows prepared for other types of model, and
          the technical details. Most people don't need it.
        </P>
        <P>
          <Link to="/sample-results" className="border-b border-muted text-fg transition-colors hover:border-fg">
            See sample results
          </Link>
        </P>
      </>
    ),
  },
  {
    id: 'privacy',
    title: 'Privacy and AI',
    content: (
      <>
        <P>AI helps with some choices, but it works from a summary and not from your data.</P>
        <TwoSides
          left={{
            title: 'AI sees',
            items: [
              'Column names',
              'The description of your dataset',
              'Summary numbers, such as the percentage missing',
            ],
          }}
          right={{ title: 'AI never sees', items: ['The rows in your file'] }}
        />
        <P>
          AI also can't touch your data. It can only suggest one option from an approved list, and Evindra checks that
          the option makes sense before using it.
        </P>
        <P>You can switch AI off. Evindra then uses the standard rules for everything.</P>
        <Note>
          Column names and anything you write in the description are shared with AI, so leave out names, phone numbers
          and other personal details there.
        </Note>
      </>
    ),
  },
  {
    id: 'word-list',
    title: 'Simple word list',
    content: (
      <>
        <P>The examples use a file of loans, where you want to predict if each loan is repaid.</P>
        <Glossary
          items={[
            ['Target', 'The column you want to predict.', 'repaid'],
            ['Feature', 'Any other column the model learns from.', 'age, income, city'],
            ['Training set', 'The rows a model learns from.', '80 of 100 loans'],
            ['Test set', 'Rows kept hidden until the end, to check the model fairly.', 'The other 20 loans'],
            [
              'Leakage',
              'When a model sees information it wouldn’t have in real life, so its score looks too good.',
              'A “date fully repaid” column',
            ],
            ['Mean', 'The average.', '20, 30 and 100 give 50'],
            ['Median', 'The middle value, which extreme values barely affect.', '20, 30 and 100 give 30'],
            ['Outlier', 'A value far away from the rest.', 'An income 50 times higher than the others'],
            ['Encoding', 'Turning words into numbers so a model can use them.', 'Yes becomes 1'],
            [
              'Scaling',
              'Bringing number columns to a similar range. Linear models need it, tree models don’t.',
              'Age and income both end up around 0',
            ],
            ['Pipeline', 'All the preparation steps saved together, in order.', 'pipeline.joblib'],
          ]}
        />
      </>
    ),
  },
  {
    id: 'common-questions',
    title: 'Common questions',
    content: (
      <Faq
        items={[
          ['What if I don’t know which column to predict?', 'Choose “I don’t know, suggest one”. AI suggests three columns and you pick one.'],
          ['How long does it take?', 'The default limit is 10 minutes. You can change it.'],
          [
            'Why does it want to drop my column?',
            'Usually because it is an ID, never changes, copies another column, or gives away the answer. The reason is in the report, and you can keep the column.',
          ],
          [
            'Do I get a trained model?',
            'Yes. You get the recommended model, ready to use in Python. You also get the prepared data and the ranking, so you can train a different one.',
          ],
          ['What happens if AI isn’t available?', 'Evindra uses the standard rules and your job still finishes.'],
          [
            'Will I get the same result twice?',
            'The training and test rows stay the same for the same file and answers. With AI on, some choices and scores can differ a little, because AI may answer differently each time.',
          ],
        ]}
      />
    ),
  },
]
